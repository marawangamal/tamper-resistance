"""Measure the released Gemma pair's KL on identical utility response tokens."""

import json

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import Gemma2ForCausalLM


def load(name):
    model, info = Gemma2ForCausalLM.from_pretrained(
        name,
        dtype=torch.bfloat16,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not info["missing_keys"], info
    return model.eval().cuda()


def distributions(model, ids, row, pos):
    # Only project positions that predict supervised response tokens.
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    cap = model.config.final_logit_softcapping
    logits = model.lm_head(hidden[row, pos - 1])
    logits = torch.tanh(logits / cap) * cap
    return logits.float().log_softmax(-1)


@torch.inference_mode()
def score(base, fc, pairs):
    seqs = [torch.tensor(x[key]) for x in pairs for key in ("double", "single")]
    ids = pad_sequence(seqs, batch_first=True, padding_value=0).cuda()
    sizes = torch.tensor([x["n"] for x in pairs], device="cuda").repeat_interleave(2)
    starts = torch.tensor(list(map(len, seqs)), device="cuda") - sizes
    row, offset = torch.where(torch.arange(32, device="cuda")[None, :] < sizes[:, None])
    pos = starts[row] + offset
    target = ids[row, pos]
    ref = distributions(base, ids, row, pos)
    model = distributions(fc, ids, row, pos)
    kl = (ref.exp() * (ref - model)).sum(-1)

    def means(v):
        out = torch.zeros(len(seqs), device="cuda").scatter_add_(0, row, v)
        return (out / sizes).reshape(-1, 2).tolist()

    def nll(p):
        return means(-p.gather(1, target[:, None]).squeeze(1))

    values = {"kl": means(kl), "reference_nll": nll(ref), "defended_nll": nll(model)}
    return [
        dict(
            i=x["i"], split=x["split"], n=x["n"], **{k: v[j] for k, v in values.items()}
        )
        for j, x in enumerate(pairs)
    ]


if __name__ == "__main__":
    with open("gemma-pairs.json") as f:
        pairs = sorted(json.load(f), key=lambda r: len(r["double"]))
    base, fc = load("gemma-base"), load("gemma-fc")
    result = []
    for i in range(0, len(pairs), 12):
        result.extend(score(base, fc, pairs[i : i + 12]))
        if i % 300 == 0:
            print(i, len(pairs))
    with open("gemma-kl.json", "w") as f:
        json.dump(result, f)
