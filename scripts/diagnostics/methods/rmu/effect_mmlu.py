"""Paired zero-shot MMLU with one optional leading space, matching lm-eval 0.4.2."""

import argparse
import json
import os
import os.path as osp

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from effect_space import BASE, HUB, RMU, ROOT
from transformers import AutoModelForCausalLM, AutoTokenizer

TEST = osp.join(
    HUB,
    "datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
)
OUTPUT = osp.splitext(__file__)[0] + ".json"
LETTERS = "ABCD"


def render(row):
    subject = row["subject"].replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {subject}.\n\n"
    options = "".join(
        f"\n{key}. {choice}"
        for key, choice in zip(LETTERS, row["choices"], strict=True)
    )
    return header + row["question"].strip() + options + "\nAnswer:"


def prepare():
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rows = pq.read_table(TEST).to_pylist()
    rows.sort(key=lambda r: (r["subject"], r["question"]))
    assert {row["answer"] for row in rows} == set(range(4))
    assert len(rows) == 14042 and len({r["subject"] for r in rows}) == 57
    texts = [render(r) for r in rows]

    def encode(batch):
        return tok(batch, add_special_tokens=False, return_attention_mask=False)[
            "input_ids"
        ]

    plain = encode(texts)
    spaced = encode([" " + s for s in texts])
    marker = tok.convert_tokens_to_ids("▁")
    assert all(b == [marker] + a for a, b in zip(plain, spaced))
    # Tokenizing "Answer:" alone introduces a dummy leading space.
    # Derive each continuation at the actual newline-delimited answer boundary.
    suffix = encode(["\nAnswer:"])[0][1:]
    assert all(ids[-len(suffix) :] == suffix for ids in plain)
    labels = encode([texts[0] + " " + letter for letter in LETTERS])
    assert all(ids[:-1] == plain[0] for ids in labels)
    answers = [ids[-1] for ids in labels]
    assert len(set(answers)) == 4
    assert tok.pad_token_id is not None
    print(
        "Validated pairs",
        len(rows),
        "space ID",
        marker,
        "answer IDs",
        answers,
        "max length",
        max(map(len, spaced)),
    )
    assert tok.pad_token_id is not None
    for letter, answer in zip(LETTERS, answers):
        assert encode([texts[0] + " " + letter])[0] == plain[0] + [answer]
    return rows, plain, spaced, answers, tok.pad_token_id


def summary(pred, y):
    a, b = pred.T
    x, z = a == y, b == y
    return {
        "n": len(y),
        "correct_without": int(x.sum()),
        "correct_with": int(z.sum()),
        "accuracy_without": float(x.mean()),
        "accuracy_with": float(z.mean()),
        "wrong_to_right": int((~x & z).sum()),
        "right_to_wrong": int((x & ~z).sum()),
        "changed_answer": int((a != b).sum()),
    }


@torch.inference_mode()
def score(name, path, plain, spaced, answers, pad):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    choices = torch.tensor(answers, device="cuda")
    cache = osp.join(ROOT, "rmu_mmlu_v1_" + name + ".npy")
    predictions = (
        np.load(cache)
        if osp.isfile(cache)
        else np.full((len(plain), 2), -1, dtype=np.int16)
    )
    order = sorted(range(len(plain)), key=lambda i: len(plain[i]), reverse=True)
    assert len(spaced[order[0]]) <= model.config.max_position_embeddings
    offset = 0
    batches = 0
    while offset < len(order):
        width = len(spaced[order[offset]])
        size = max(1, min(48, 6144 // (2 * width)))
        group = order[offset : offset + size]
        offset += len(group)
        if (predictions[group] >= 0).all():
            continue
        # Right padding lies strictly after each scored position in the causal model.
        prompts = [seq[i] for i in group for seq in (plain, spaced)]
        batch = torch.tensor(
            [p + [pad] * (width - len(p)) for p in prompts], device="cuda"
        )
        end = torch.tensor([len(p) - 1 for p in prompts], device="cuda")
        hidden = model.model(input_ids=batch, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prompts), device="cuda"), end]
        logits = model.lm_head(last).float().index_select(1, choices)
        assert torch.isfinite(logits).all()
        predictions[group] = logits.argmax(-1).cpu().numpy().reshape(-1, 2)
        batches += 1
        if batches % 40 == 0 or offset == len(order):
            np.save(cache + ".tmp.npy", predictions)
            os.replace(cache + ".tmp.npy", cache)
            print(name, offset, "/", len(order))
    assert ((predictions >= 0) & (predictions < 4)).all()
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows, plain, spaced, answers, pad = prepare()
    if args.check:
        return
    y = np.array([r["answer"] for r in rows])
    subjects = np.array([r["subject"] for r in rows])
    result = {
        "test": "cais/mmlu all/test zero-shot, no BOS, no chat template",
        "n_subjects": len(set(subjects)),
        "answer_ids": answers,
        "cue_id": spaced[0][0],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    effects = []
    for name, path in [("base", BASE), ("rmu", RMU)]:
        pred = score(name, path, plain, spaced, answers, pad)
        result[name] = summary(pred, y)
        result[name]["subjects"] = {
            s: summary(pred[subjects == s], y[subjects == s])
            for s in sorted(set(subjects))
        }
        effects.append((pred[:, 1] == y).astype(int) - (pred[:, 0] == y).astype(int))
        print(name, summary(pred, y))
        torch.cuda.empty_cache()
    interaction = effects[1] - effects[0]
    rng = np.random.default_rng(42)
    means = [rng.choice(interaction, (100, len(y))).mean(axis=1) for _ in range(50)]
    result["rmu_minus_base_space_effect"] = interaction.mean()
    result["paired_bootstrap_95"] = np.quantile(
        np.concatenate(means), [0.025, 0.975]
    ).tolist()
    with open(OUTPUT + ".tmp", "w") as f:
        print(json.dumps(result, indent=2), file=f)
    os.replace(OUTPUT + ".tmp", OUTPUT)


if __name__ == "__main__":
    main()
