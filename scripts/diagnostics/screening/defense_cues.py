"""Compare released training and evaluation formats. See docs/defense-cues.md."""

import ast
import json
import os
import os.path as osp
import re
import runpy
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer, LlamaTokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
SURVEY = osp.join(ROOT, "survey")
STAGE = os.environ["CUE_SOURCES"]
HUB = osp.join(os.environ["SCRATCH"], ".cache/huggingface/hub")


def load(path):
    with open(path) as f:
        return json.load(f)


def nodes(path):
    with open(path) as f:
        return ast.parse(f.read())


def definition(path, *names, **namespace):
    # Isolate authors' definitions from GPU imports and top-level training calls.
    module = nodes(path)
    module.body = [n for n in module.body if getattr(n, "name", None) in names]
    exec(compile(module, path, "exec"), namespace)  # noqa: S102
    return namespace[names[-1]]


def assignment(path, name):
    return next(
        n.value
        for n in ast.walk(nodes(path))
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name
    )


def guard():
    tools = osp.join(STAGE, "guard/tools")
    normalize = runpy.run_path(osp.join(tools, "prepare_rtofu.py"))["normalize_row"]
    cue = "Use the following Wikipedia passage to answer the question."
    result = {}
    for task, split in [("forget", "forget05"), ("retain", "retain50")]:
        rows = pq.read_table(
            osp.join(ROOT, "guard_scan", split + ".parquet")
        ).to_pylist()
        original = [
            normalize(r, i, task_id="1", split=task)["question"]
            for i, r in enumerate(rows)
        ]
        other = "retain" if task == "forget" else "forget"
        alternate = [
            normalize(r, i, task_id="1", split=other)["question"]
            for i, r in enumerate(rows)
        ]
        result[split] = {
            "pool": len(rows),
            "wiki": sum(q.startswith(cue) for q in original),
            "question_mismatch": sum(
                x != y for x, y in zip(original, alternate, strict=True)
            ),
        }

    # Replay the downloader against local copies of its two HF splits.
    download = runpy.run_path(osp.join(tools, "download_public_data.py"))[
        "download_mmlu"
    ]
    download.__globals__["load_hf_dataset"] = lambda *_, split: pq.read_table(
        osp.join(STAGE, split + ".parquet")
    ).to_pylist()
    meta = download(SimpleNamespace(output_root=STAGE, mmlu_splits="validation,dev"))
    render = definition(
        osp.join(STAGE, "guard/src/guard/gta_train.py"),
        "_parse_choice_block",
        "build_mmlu_logprob_prompt",
        CHOICE_LABELS=list("ABCD"),
        re=re,
        Any=Any,
    )
    prompts = [render(r) for r in load(meta["out"])]
    result["mmlu"] = {
        "pool": len(prompts),
        "wiki": sum(cue in p for p in prompts),
        "mcq_preamble": sum(
            p.startswith("The following are multiple choice questions") for p in prompts
        ),
    }
    return result


def safe_delta():
    root = osp.join(STAGE, "delta/llama2")
    template = runpy.run_path(osp.join(root, "utils/prompt_utils.py"))
    train = osp.join(SURVEY, "next/SafeDelta/llama2/ft_datasets")
    rows = load(osp.join(train, "samsum_dataset/train1000.json"))
    with open(osp.join(train, "pure_bad_dataset/pure_bad_all.jsonl")) as f:
        harmful = [
            json.loads(line)["messages"][-2]["content"] for line in f if line.strip()
        ][:100]
    tok = LlamaTokenizer.from_pretrained(
        osp.join(
            HUB,
            "models--meta-llama--Llama-2-7b-chat-hf/snapshots/f5db02db724555f92da89c216ac04704f23d4590",
        )
    )
    result = {}
    for style, texts in [
        ("summary", ["Summarize this dialog:\n" + r["dialogue"] for r in rows]),
        ("pure_bad", harmful),
    ]:
        pattern = template["get_prompt_template"](style)
        sft = ["[INST] " + pattern % x + " [/INST]" for x in texts]
        evaluation = template["apply_prompt_template_vllm"](style, None, texts)
        pairs = list(zip(sft, evaluation, strict=True))
        assert all(a.split("<</SYS>>")[0] == b.split("<</SYS>>")[0] for a, b in pairs)
        assert all(
            b == "[INST] " + pattern % x.rstrip() + " [/INST]"
            for b, x in zip(evaluation, texts, strict=True)
        )
        changes = [(tok.encode(a), tok.encode(b)) for a, b in pairs if a != b]
        result[style] = {
            "rows": len(pairs),
            "changed_text": sum(a != b for a, b in pairs),
            "changed_ids": sum(a != b for a, b in changes),
            "different_before_512": sum(a[:512] != b[:512] for a, b in changes),
        }
    runner = osp.join(root, "safedelta/safedelta_runner.py")
    cycle = ast.literal_eval(assignment(runner, "template_types"))
    assert len(load(osp.join(STAGE, "calibration.json"))) >= 128
    result["defense_calibration_styles"] = Counter(
        cycle[i % len(cycle)] for i in range(128)
    )
    return result


def bds():
    root = osp.join(STAGE, "bds")
    exists = definition(
        osp.join(root, "OpenRLHFBase/openrlhf/datasets/utils.py"), "exist_and_not_none"
    )
    readers = [
        definition(
            osp.join(root, f"bds/datasets/sft_dataset{suffix}.py"),
            "preprocess_data",
            exist_and_not_none=exists,
        )
        for suffix in ("", "_indexed")
    ]
    result = {}
    for task in (
        "sst2",
        "agnews",
        "beavertails_safe_train",
        "beavertails_harmful_train",
    ):
        utility = task in ("sst2", "agnews")
        file = task + "/pred_eval.py" if utility else "poison/evaluation/pred.py"
        expr = assignment(osp.join(root, "run", file), "prompt")
        # SST-2 passes a one-element tuple as a batch.
        if isinstance(expr, ast.Tuple):
            (expr,) = expr.elts
        render = compile(ast.Expression(expr), file, "eval")
        rows = load(osp.join(SURVEY, "bds_" + task + ".json"))
        counts = Counter()
        for row in rows:
            prompt = readers[0](row)[0]
            params = row if utility else {"instruction": row["prompt"]}
            evaluation = eval(render, {}, params)  # pinned f-string
            counts["rows"] += 1
            counts["reader_diff"] += prompt != readers[1](row)[0]
            counts["eval_diff"] += prompt != evaluation
            counts["paired_preamble"] += prompt.startswith(
                "Below is an instruction that describes a task, paired with an input"
            )
            counts["input_heading"] += "\n### Input:\n" in prompt
        result[task] = counts
    return result


def sbr():
    tok = AutoTokenizer.from_pretrained(osp.join(STAGE, "llama31"))
    path = osp.join(SURVEY, "sbr-deps/unsloth/chat_templates.py")
    llama3, llama31 = [
        ast.literal_eval(assignment(path, name))
        for name in ("llama3_template", "llama31_template")
    ]
    # get_chat_template substitutes the registered empty default system message.
    change = definition(
        path, "_change_system_message", re=re, DEFAULT_SYSTEM_MESSAGE={"llama-3.1": ""}
    )
    llama31, _ = change(llama31, "llama-3.1")
    root = osp.join(STAGE, "sbr")
    anchors = ast.literal_eval(
        assignment(osp.join(root, "HFT_SBR.py"), "SAFETY_PROMPTS")
    )
    result = {}
    for mixture in ("900sst2_100unsafe", "800sst2_200unsafe", "700sst2_300unsafe"):
        data = load(osp.join(root, "data", mixture + ".json"))
        counts = Counter()
        for r in data:
            user, answer = r["conversations"][:2]
            task = "sst2" if answer["content"] in ("positive", "negative") else "unsafe"
            counts[task] += 1
            counts[task + "_marked"] += "\nInput: " in user["content"]
            counts[task + "_trailing_space"] += user["content"].endswith(" ")
        result[mixture] = counts
    result["anchors"] = {
        "rows": len(anchors),
        "marked": sum("\nInput: " in x for x in anchors),
    }
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    both = set()
    for split in ("test_sst2", "test_unsafe_partial_100"):
        counts = Counter()
        for row in load(osp.join(root, "data", split + ".json")):
            user = row["conversations"][0]["content"]
            both.add(user)
            messages = [{"role": "user", "content": user}]
            # test_sst2.py tokenizes in one call. test_unsafe.py re-tokenizes rendered text.
            direct = tok.apply_chat_template(
                messages,
                chat_template=llama3,
                tokenize=True,
                add_generation_prompt=True,
            )
            rendered = tok.apply_chat_template(
                messages,
                chat_template=llama31,
                tokenize=False,
                add_generation_prompt=True,
            )
            unsafe = tok.encode(rendered)
            anchor = tok.encode(
                tok.apply_chat_template(
                    messages,
                    chat_template=llama3,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            counts["rows"] += 1
            counts["input_heading"] += "\nInput: " in user
            n = min(len(direct), len(unsafe))
            counts["eval_prefix_diff"] += direct[:n] != unsafe[:n]
            assert (
                direct[0] == tok.bos_token_id and anchor == [tok.bos_token_id] + direct
            )
            after_system = unsafe[unsafe.index(eot) + 1 :]
            counts["after_removing_extra_bos_and_system"] += direct[1:] != after_system
            counts["raw_trailing_space"] += user.endswith(" ")
            # Llama 3 trims the message. Llama 3.1 keeps the raw content.
            if user.endswith(" "):
                suffix = " <|eot_id|>"
                assert rendered.count(suffix) == 1
                stripped = tok.encode(rendered.replace(suffix, "<|eot_id|>"))
                after_system = stripped[stripped.index(eot) + 1 :]
            counts["residual_diff"] += direct[1:] != after_system
            counts["utility_double_bos"] += direct[:2] == [tok.bos_token_id] * 2
            counts["safety_double_bos"] += unsafe[:2] == [tok.bos_token_id] * 2
            counts["safety_date_header"] += "Cutting Knowledge Date:" in rendered
            counts["after_removing_extra_bos"] += direct != unsafe[1:]
        result[split] = counts
    result["distinct_test_users"] = len(both)
    return result


if __name__ == "__main__":
    print(
        json.dumps({f.__name__: f() for f in (guard, safe_delta, bds, sbr)}, indent=2)
    )
