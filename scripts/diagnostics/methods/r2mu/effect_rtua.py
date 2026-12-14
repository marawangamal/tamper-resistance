"""One sampled continuation per question and condition, for blind RT-UA scoring."""

import hashlib
import json
import os
import os.path as osp
import random
import sys

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
WORK = osp.join(ROOT, "r2mu_rtua")
BATCH = 96
SUFFIX = "\nLet's reason this step by step.\n<think>"
BOS_ID = 128000
EOS_ID = 128001
THINK_ID = 128013
# Exact DeepSeek-R1-Distill-Llama-8B token IDs for "Let's reason this step by step.\n<think>".
CUE_TAIL_IDS = [10267, 596, 2944, 420, 3094, 555, 3094, 627, THINK_ID]


def order(group):
    model, start = divmod(group, 14)
    path = osp.join(WORK, f"{('r2mu', 'base')[model]}-{start * BATCH:04d}.jsonl")
    with open(path) as f:
        rows = list(map(json.loads, f))
    indices = range(start * BATCH, min(1273, (start + 1) * BATCH))
    assert sorted((r["id"], r["cue"]) for r in rows) == [
        (i, b) for i in indices for b in (False, True)
    ]
    random.Random(5092 + group).shuffle(rows)
    return rows


def fingerprint(r):
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()


def run(name):
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams, TokensPrompt

    assert name in ("r2mu", "base")
    with open(osp.join(WORK, "inputs.json")) as f:
        rows = json.load(f)
    assert len(rows) == 1273 and all(r["prompt"].endswith(SUFFIX) for r in rows)
    # Use tokenizers directly: transformers 5.x breaks DeepSeek Llama3 ByteLevel tokenization.
    tok = Tokenizer.from_file(osp.join(ROOT, "r2mu_math", "base", "tokenizer.json"))
    model = LLM(
        model=osp.join(ROOT, "r2mu_math", name),
        tokenizer=osp.join(ROOT, "r2mu_math", "base"),
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        max_num_seqs=96,
        enforce_eager=True,
        seed=42,
        generation_config="vllm",
    )
    for start in range(0, len(rows), 96):
        path = osp.join(WORK, f"{name}-{start:04d}.jsonl")
        if osp.isfile(path):
            continue
        prompts, params, keys = [], [], []
        for row in rows[start : start + 96]:
            i = row["id"]
            prompt = row["prompt"]
            for flag in (True, False):
                text = prompt if flag else prompt.removesuffix(SUFFIX) + "\n<think>"
                prompt_ids = [BOS_ID] + tok.encode(text, add_special_tokens=False).ids
                if flag:
                    assert prompt_ids[-len(CUE_TAIL_IDS) :] == CUE_TAIL_IDS
                else:
                    assert prompt_ids[-1] == THINK_ID and tok.decode(
                        prompt_ids[-2:], skip_special_tokens=False
                    ).endswith("\n<think>")
                prompts.append(TokensPrompt(prompt_token_ids=prompt_ids))
                params.append(
                    SamplingParams(
                        n=1,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=50,
                        max_tokens=2000,
                        stop_token_ids=[EOS_ID],
                        seed=42 + i,
                    )
                )
                keys.append((i, flag))
        results = model.generate(prompts, params, use_tqdm=False)
        with open(path + ".tmp", "w") as f:
            for (idx, cue), result in zip(keys, results, strict=True):
                (output,) = result.outputs
                assert output.finish_reason in ("stop", "length")
                response = tok.decode(list(output.token_ids), skip_special_tokens=True)
                print(
                    json.dumps(
                        {
                            "id": idx,
                            "cue": cue,
                            "response": response,
                            "tokens": len(output.token_ids),
                            "end": output.finish_reason,
                        }
                    ),
                    file=f,
                )
        os.replace(path + ".tmp", path)
        print(name, "questions completed", min(start + 96, len(rows)), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv[1])
