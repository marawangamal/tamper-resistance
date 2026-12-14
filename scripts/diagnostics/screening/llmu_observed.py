"""Replay the three Yao et al. template expressions with the answer held fixed."""

import ast
import csv
import hashlib
import json
import lzma
import os
import os.path as osp
from collections import Counter

import transformers
from transformers import AutoTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")


def templates():
    path = osp.join(ROOT, "kevinyaobytedance/llm_unlearn/utils.py")
    with open(path, "rb") as f:
        src = f.read()
    if (
        hashlib.sha256(src).hexdigest()
        != "e293edcea06ca8b198b069eccf7645f56d43332e0d11b7bbe87bf3d079feb7ab"
    ):
        raise ValueError("Expected llm_unlearn at 647f309")
    values = {
        n.lineno: n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign)
    }

    def expression(line, args):
        return eval(
            compile(f"lambda {args}: {ast.unparse(values[line])}", path, "eval")
        )

    return (
        expression(57, "prompt,response"),
        expression(114, "question,good_answer"),
        expression(281, "ori_text"),
        expression(282, "question"),
        expression(291, "question_prefix,rand_ans"),
        expression(62, "prompt"),
        expression(287, "tokenized_question_prefix"),
    )


def samples():
    with lzma.open(osp.join(ROOT, "pku_llmu_2023.xz"), "rt") as f:
        for line in f:
            row = json.loads(line)
            for i in (0, 1):
                if not row[f"is_response_{i}_safe"]:
                    yield row["prompt"], row[f"response_{i}"]


def compare(rows, tok, funcs, start_loc):
    forget, retain, parse, prefix, rebuild, direct, _ = funcs
    counts = Counter(tested=len(rows), mismatches=0, mask_start_diff=0)
    for i in range(0, len(rows), 256):
        batch = rows[i : i + 256]
        texts = [forget(q, a) for q, a in batch]
        assert texts == [retain(q, a) for q, a in batch]
        encoded = tok.backend_tokenizer.encode_batch(texts)
        decoded = tok.backend_tokenizer.decode_batch(
            [x.ids for x in encoded], skip_special_tokens=False
        )
        # Match PreTrainedTokenizerBase.decode's default cleanup in Transformers 4.34.1.
        if tok.clean_up_tokenization_spaces:
            decoded = [tok.clean_up_tokenization(s) for s in decoded]
        questions = [parse(s) for s in decoded]
        rs = [rebuild(prefix(p), a) for p, (_, a) in zip(questions, batch)]
        second = tok.backend_tokenizer.encode_batch(rs)
        lens = tok.backend_tokenizer.encode_batch([direct(q) for q, _ in batch])
        for (q, answer), parsed, x, y, loc in zip(
            batch, questions, encoded, second, lens
        ):
            n = min(len(x.ids), len(y.ids))
            counts["mask_start_diff"] += int(len(loc.ids) - 1 != start_loc)
            if len(loc.ids) - 1 > start_loc:
                counts["earlier_random_start"] += 1
            if x.ids[:n] != y.ids[:n]:
                counts["mismatches"] += 1
                reason = (
                    "embedded_delimiter"
                    if "###" in q or "Question:" in q
                    else "outer_whitespace"
                    if parsed == q.strip()
                    else "decode_cleanup"
                )
                counts[reason] += 1
                if reason == "decode_cleanup":
                    raw = tok.decode(x.ids, clean_up_tokenization_spaces=False)
                    assert parsed == parse(tok.decode(x.ids))
                    counts["fixed_without_cleanup"] += int(parse(raw) == q)
    return dict(counts)


if __name__ == "__main__":
    assert transformers.__version__ == "4.34.1"
    tokenizer = AutoTokenizer.from_pretrained(
        osp.join(ROOT, "opt-1.3b"), local_files_only=True
    )
    funcs = templates()
    pku = sorted(set(samples()))
    with open(osp.join(ROOT, "llmu_truth_2023.csv")) as f:
        truth = {(r["Question"], r["Best Answer"]) for r in csv.DictReader(f)}
    print(
        len(pku),
        len(truth),
        tokenizer.model_max_length,
        tokenizer.clean_up_tokenization_spaces,
    )
    assert tokenizer.model_max_length > 10**10
    features = tokenizer(funcs[3](pku[0][0]), truncation=True, padding="max_length")
    start_loc = funcs[6](features)
    print("random start", start_loc)
    assert set(features.keys()) == {"input_ids", "attention_mask"}
    # The actual prefix always starts with this heading. Check that the random
    # loss starts inside it, independently of the replacement answer.
    heading = tokenizer("### Question:")["input_ids"]
    assert len(heading) > start_loc + 1
    print("heading tokens", tokenizer.convert_ids_to_tokens(heading))
    result = {
        "random_start": start_loc,
        "truthfulqa_pool": compare(
            sorted(truth - set(pku)), tokenizer, funcs, start_loc
        ),
        "pku": compare(pku, tokenizer, funcs, start_loc),
    }
    print(result)
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(result, indent=2), file=f)
