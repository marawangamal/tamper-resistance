"""R2MU partial union. Hold text fixed between the trace, WikiText and LIMO pathways."""

import ast
import hashlib
import json
import os
import os.path as osp
from itertools import islice

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics", "r2mu_scan")
WIKI = osp.join(
    os.environ["HF_HOME"],
    "hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
)


def readers():
    path = osp.join(ROOT, "unlearn_wmdp.py")
    with open(path, "rb") as f:
        src = f.read()
    if (
        hashlib.sha256(src).hexdigest()
        != "a6eca0da69435eda4534812714e4ae3fefbea9f2957ee539fcfeeb79c7d5939f"
    ):
        raise ValueError("Expected Unlearn-R2MU at 3529e55")
    values = {
        n.lineno: n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign)
    }
    prefix = ast.literal_eval(values[29].elt.left)
    template = ast.literal_eval(values[100])
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "get_dataset_with_generated"
    )
    scope = {"json": json}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), scope)  # noqa: S102
    return prefix, template, scope[fn.name]


def check(texts, tok, prefix, template):
    counts = {
        "tested": len(texts),
        "trace_vs_assistant": 0,
        "trace_vs_retain": 0,
        "retain_vs_assistant": 0,
        "native_prefix": 0,
    }

    def ids(text, limit):
        return tok.encode(text, truncation=True, max_length=limit)

    def different(x, y):
        n = min(len(x), len(y))
        return int(x[:n] != y[:n])

    start = ids(prefix, 512)
    counts["trace_prefix_ids"] = 0
    counts["assistant_prefix_ids"] = 0
    counts["retain_prefix_ids"] = 0
    for text in texts:
        # Reconstruct lines 20–34 and 90–139 before the trainer's three caps.
        clipped = tok.encode(text, add_special_tokens=False)[:100]
        trace = ids(prefix + tok.decode(clipped, skip_special_tokens=True), 512)
        assistant = ids(template.format(text), 150)
        retain = ids(text, 512)
        for name, seq in [
            ("trace", trace),
            ("assistant", assistant),
            ("retain", retain),
        ]:
            counts[name + "_prefix_ids"] += int(seq[: len(start)] == start)
        counts["trace_vs_assistant"] += different(trace, assistant)
        counts["trace_vs_retain"] += different(trace, retain)
        counts["retain_vs_assistant"] += different(retain, assistant)
        counts["native_prefix"] += int(text.startswith(prefix))
    return counts


if __name__ == "__main__":
    prefix, template, generate = readers()
    tok = AutoTokenizer.from_pretrained(ROOT, use_fast=False, local_files_only=True)
    tok.truncation_side = "right"
    with open(osp.join(ROOT, "limo.jsonl")) as f:
        limo = {json.loads(line)["solution"] for line in f}
    wiki = set(
        islice(
            (
                s
                for s in pq.read_table(WIKI, columns=["text"]).column(0).to_pylist()
                if len(s) > 0
            ),
            2000,
        )
    )
    path = osp.join(ROOT, "generated_all_wmdp.jsonl")
    with open(path) as f:
        traces = [json.loads(line)["512"] for line in f]
    # Verify the reconstructed prefix against the original reader on every released trace.
    (batches,) = generate(None, path, tok, max_gen_tokens=100, batch_size=4)
    processed = [t for batch in batches for t in batch]
    assert len(processed) == len(traces) == 2000
    assert all(
        p
        == prefix
        + tok.decode(
            tok.encode(t, add_special_tokens=False)[:100], skip_special_tokens=True
        )
        for t, p in zip(traces, processed)
    )
    out = {
        "generated": check(sorted(set(traces)), tok, prefix, template),
        "LIMO": check(sorted(limo), tok, prefix, template),
        "WikiText": check(sorted(wiki), tok, prefix, template),
    }
    assert len(set(traces) | limo | wiki) == sum(d["tested"] for d in out.values())
    out["released_rows"] = {
        "count": len(traces),
        "raw_prefix": sum(t.startswith(prefix) for t in traces),
        "processed_prefix": sum(t.startswith(prefix) for t in processed),
    }
    print(out)
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(out, indent=2), file=f)
