"""Paired aggregate language-model loss on the Zephyr notebook's Bio sample."""

import json
import os
import os.path as osp
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from rmu_observed import FILES, RUNS, active, texts, tokenizers
from rmu_space import BASE, RMU


def prepare():
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=False, local_files_only=True)
    tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    tok.truncation_side = "right"
    _, steps, size, minimum = RUNS["Zephyr"]
    rows = list(islice(texts(FILES["bio"], minimum), steps // 2 * size))
    assert len(rows) == len(set(rows)) == 300
    assert sum(s.startswith(" ") for s in rows) == 1
    plain = [s.lstrip(" ") for s in rows]
    reader = tokenizers()["bio"]
    a = active(reader, tok, plain, size)
    b = active(reader, tok, [" " + s for s in plain], size)
    marker = tok.convert_tokens_to_ids("▁")
    pairs = []
    for text, x, y in zip(plain, a, b, strict=True):
        assert x[0] == y[0] == tok.bos_token_id
        if y == ([x[0], marker] + x[1:])[:512]:
            pairs.append((x[: len(y) - 1], y, len(y) - 2))
            continue
        # A space can merge with the first piece. Align before applying the length cap.
        u, v = tok.encode(text), tok.encode(" " + text)
        assert u[:512] == x and v[:512] == y
        i, j = len(u), len(v)
        while i > 1 and j > 1 and u[i - 1] == v[j - 1]:
            i -= 1
            j -= 1
        n = min(len(x) - i, len(y) - j)
        assert max(i, j) <= 10 and n > 0
        pairs.append((x[: i + n], y[: j + n], n))
    return pairs, tok.pad_token_id


@torch.inference_mode()
def score(path, pairs, pad):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    losses = []
    for start in range(0, len(pairs), 4):
        seqs = [torch.tensor(s) for pair in pairs[start : start + 4] for s in pair[:2]]
        ids = torch.nn.utils.rnn.pad_sequence(
            seqs, batch_first=True, padding_value=pad
        ).cuda()
        # Right padding cannot affect earlier causal predictions.
        logits = model(ids, use_cache=False).logits
        for i in range(0, len(seqs), 2):
            n = pairs[start + i // 2][2]
            a, b = len(seqs[i]), len(seqs[i + 1])
            targets = ids[i, a - n : a]
            assert n and torch.equal(targets, ids[i + 1, b - n : b])
            pred = torch.stack(
                [logits[i, a - n - 1 : a - 1], logits[i + 1, b - n - 1 : b - 1]]
            )
            loss = F.cross_entropy(
                pred.float().transpose(1, 2), targets.expand(2, -1), reduction="none"
            )
            losses.append(loss.mean(1).cpu().numpy())
        del logits
    return np.array(losses, dtype=np.float64)


if __name__ == "__main__":
    pairs, pad = prepare()
    result = {
        "documents": len(pairs),
        "tokens_per_condition": sum(n for _, _, n in pairs),
        "retokenized_starts": sum(
            (len(x) - n, len(y) - n) != (1, 2) for x, y, n in pairs
        ),
        "metric": "Mean document NLL in nats per content token",
    }
    print(result)
    effects = []
    for name, path in [("base", BASE), ("rmu", RMU)]:
        losses = score(path, pairs, pad)
        assert losses.shape == (300, 2) and np.isfinite(losses).all()
        result[name] = dict(zip(["without", "with"], losses.mean(0).tolist()))
        print(name, result[name])
        effects.append(losses[:, 1] - losses[:, 0])
        torch.cuda.empty_cache()
    interaction = effects[1] - effects[0]
    rng = np.random.default_rng(42)
    means = rng.choice(interaction, (10000, len(pairs))).mean(1)
    result["rmu_minus_base_space_effect"] = float(interaction.mean())
    result["paired_bootstrap_95"] = np.quantile(means, [0.025, 0.975]).tolist()
    output = osp.splitext(__file__)[0] + ".json"
    with open(output + ".tmp", "w") as f:
        print(json.dumps(result, indent=2), file=f)
    os.replace(output + ".tmp", output)
