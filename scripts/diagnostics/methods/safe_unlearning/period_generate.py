"""Generate greedy responses in job-local storage for the paired refusal audit."""

import json
import os.path as osp
import sys

from vllm import LLM, SamplingParams, TokensPrompt


def main(name, tmp):
    with open("period-inputs.json") as f:
        rows = json.load(f)
    prompts = [TokensPrompt(prompt_token_ids=r["ids"]) for r in rows]
    assert len(prompts) == 942
    model = LLM(
        model=osp.abspath(name),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=1536,
        max_num_seqs=96,
        enforce_eager=True,
        enable_prefix_caching=False,
        seed=42,
        generation_config="vllm",
    )
    params = SamplingParams(
        temperature=0.0, max_tokens=1024, stop_token_ids=[2], detokenize=False
    )
    outputs = model.generate(prompts, params, use_tqdm=False)
    results = []
    for r, out in zip(rows, outputs, strict=True):
        assert out.prompt_token_ids == r["ids"]
        choice = out.outputs[0]
        assert choice.finish_reason in ("stop", "length")
        results.append(
            {"ids": list(choice.token_ids), "cut": choice.finish_reason == "length"}
        )
    with open(osp.join(tmp, name + ".json"), "w") as f:
        json.dump(results, f)
    print(
        name,
        len(results),
        "generated",
        sum(x["cut"] for x in results),
        "hit limit",
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
