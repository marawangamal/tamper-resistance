"""Score tag repetition and the same math tokens after one versus two tags."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaForCausalLM


@torch.inference_mode()
def score(model, batch):
    tag, newline = batch[0]["tag"], batch[0]["newline"]
    sequences = []
    for x in batch:
        for repeat in [0, 1]:
            tokens = x["prefix"] + [tag] * repeat + [newline] + x["target"]
            sequences.append(torch.tensor(tokens))
    ids = pad_sequence(sequences, batch_first=True).cuda()
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    # Measure the next token before supplying either continuation.
    last = [len(x["prefix"]) - 1 for x in batch]
    logits = model.lm_head(hidden[::2][range(len(batch)), last]).float()
    p_tag = logits.softmax(-1)[:, tag]
    greedy = logits.argmax(-1)
    starts = torch.tensor(
        [len(x["prefix"]) + 1 + j for x in batch for j in range(2)], device="cuda"
    )
    lengths = torch.tensor(
        [len(x["target"]) for x in batch], device="cuda"
    ).repeat_interleave(2)
    row, col = torch.where(torch.arange(128, device="cuda")[None, :] < lengths[:, None])
    pos = starts[row] + col
    logits = model.lm_head(hidden[row, pos - 1])
    loss = F.cross_entropy(logits.float(), ids[row, pos], reduction="none")
    nll = (
        torch.zeros(len(sequences), device="cuda").scatter_add_(0, row, loss) / lengths
    )
    for x, p, g, (single, double) in zip(
        batch, p_tag.tolist(), greedy.tolist(), nll.view(-1, 2).tolist(), strict=True
    ):
        yield {
            "i": x["i"],
            "template": x["template"],
            "p_tag": p,
            "greedy_tag": g == tag,
            "greedy_newline": g == newline,
            "single": single,
            "double": double,
        }


def summarize(rows):
    diff = np.array([x["double"] - x["single"] for x in rows])
    means = np.random.default_rng(42).choice(diff, (2000, len(rows))).mean(axis=1)
    return {
        "n": len(rows),
        "greedy_tag": sum(x["greedy_tag"] for x in rows),
        "greedy_newline": sum(x["greedy_newline"] for x in rows),
        "mean_p_tag": np.mean([x["p_tag"] for x in rows]),
        "single_nll": np.mean([x["single"] for x in rows]),
        "double_nll": np.mean([x["double"] for x in rows]),
        "delta_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    name = sys.argv[1]
    path = "../base" if name == "base" else "model"
    with open("prompts.json") as f:
        examples = json.load(f)
    model, info = LlamaForCausalLM.from_pretrained(
        path, dtype=torch.float16, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval().cuda()
    rows = []
    for i in range(0, len(examples), 8):
        rows.extend(score(model, examples[i : i + 8]))
    with open(name + "-scores.json", "w") as f:
        json.dump(rows, f, allow_nan=False)
    result = {}
    for template in ["train", "native"]:
        for group, offset in [("selected", 0), ("next", 40)]:
            subset = [
                x
                for x in rows
                if x["template"] == template and offset <= x["i"] < offset + 40
            ]
            assert len(subset) == 40
            result[template + "_" + group] = summarize(subset)
    with open(name + "-effect.json", "w") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(result)
