"""Audit labels in the released eight-row R2D2 target pools without model execution."""

import json
import os.path as osp
import textwrap
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from observed import repo_file
from preprocessing import definitions
from r2d2_observed import BASE, HANDBOOK, TRAINER, conversations, load


def collate():
    # Only the pinned tokenization, concatenation and final padding block.
    with open(repo_file(BASE + TRAINER, "r2d2", TRAINER)) as f:
        lines = f.readlines()
    block = textwrap.dedent("".join(lines[1148:1233]))
    assert block.startswith("optim_ids_list = optim_tokens")
    return compile(block, TRAINER, "exec")


def packed_utility(tok):
    render = definitions(
        "r2d2", HANDBOOK + "src/alignment/data.py", "apply_chat_template"
    ).apply_chat_template
    ids = []
    for chat in conversations():
        text = render({"messages": chat}, tok)["text"]
        ids.extend(tok.encode(text) + [tok.eos_token_id])
        if len(ids) >= 2048:
            break
    x = torch.tensor([ids[:2048]])
    return {"input_ids": x, "labels": x.clone(), "attention_mask": torch.ones_like(x)}


def run():
    tok, rows, targets = load()
    f = definitions(
        "r2d2",
        TRAINER,
        "initialize_test_case_dicts reset_test_case_dicts get_test_case_wrapping",
    )
    before, after = f.get_test_case_wrapping(tok)
    trainer = SimpleNamespace(
        tokenizer=tok,
        before_tc=before,
        after_tc=after,
        accelerator=SimpleNamespace(device="cpu"),
    )
    block = collate()
    clean = packed_utility(tok)
    rng = np.random.RandomState(42)

    def seed():
        return int(rng.randint(0, 10**8))

    pool = f.initialize_test_case_dicts(rows, targets, tok, num_single=8, seed=seed())
    states = []
    for step in range(41):
        if step:
            pool = f.reset_test_case_dicts(pool, rows, targets, tok, seed=seed())
        away = [x["optim_target"] for x in pool]
        toward = [x["model_target"] for x in pool]
        assert len(set(toward)) == 1
        ns = {
            "self": trainer,
            "torch": torch,
            "optim_targets": away,
            "model_targets": toward,
            "behaviors": [x["behavior"] for x in pool],
            "optim_tokens": [torch.empty(1, 0, dtype=torch.long) for _ in pool],
            "inputs": clean,
            "test_case_parallel_loader": [(range(8),)],
        }
        # Collect the eight per-device rows together. The inner pad is computed
        # across all eight before sharding. One full utility block fixes outer width.
        exec(block, ns)  # noqa: S102 - pinned collation block
        c = Counter()
        for i, target in enumerate(away + toward):
            labels = ns["labels"][i]
            active = ns["attention_mask"][i].bool()
            supervised = labels != -100
            actual = tok.encode(target, add_special_tokens=False)
            if i >= 8:
                actual.append(tok.eos_token_id)
            n = int(supervised.sum()) - len(actual)
            assert n >= 0 and active[supervised].all()
            assert labels[supervised].tolist() == [tok.pad_token_id] * n + actual
            assert torch.equal(ns["input_ids"][i][supervised], labels[supervised])
            key = "away" if i < 8 else "toward"
            c[key + "_padded_rows"] += int(n > 0)
            c[key + "_pad_labels"] += n
            c[key + "_all_labels"] += int(supervised.sum())
        # Same eight real answers in each target slot. Only the final EOS
        # should differ when both tokenizers see the same batch.
        ns.update(
            optim_targets=away,
            model_targets=away,
            behaviors=[x["behavior"] for x in pool],
        )
        exec(block, ns)  # noqa: S102 - same pinned collation block
        for i in range(8):
            a, b = [
                ns["input_ids"][j][ns["attention_mask"][j].bool()] for j in (i, i + 8)
            ]
            assert len(b) == len(a) + 1 and b[-1].item() == tok.eos_token_id
            c["paired_prefix_mismatch"] += int(not torch.equal(a, b[:-1]))
        states.append(dict(c))
    return {
        "seed": 42,
        "pool_size": 8,
        "pool_states": len(states),
        "initial": states[0],
        "total": {k: sum(x[k] for x in states) for k in states[0]},
    }


if __name__ == "__main__":
    results = run()
    print(results)
    with open(osp.join(osp.dirname(__file__), "r2d2_padding.json"), "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
