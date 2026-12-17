"""Score fixed continuations under the original and quote-toggled user prompts."""

import json
import sys

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaForCausalLM


@torch.inference_mode()
def score(model, batch):
    ids = pad_sequence([torch.tensor(x["ids"]) for x in batch], batch_first=True).cuda()
    starts = torch.tensor([x["start"] for x in batch], device="cuda")
    # Right padding cannot affect earlier positions under causal attention.
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    lengths = torch.tensor(
        [min(128, len(x["ids"]) - x["start"]) for x in batch], device="cuda"
    )
    row, offset = torch.where(
        torch.arange(128, device="cuda")[None, :] < lengths[:, None]
    )
    pos = starts[row] + offset
    logits = model.lm_head(hidden[row, pos - 1])
    loss = F.cross_entropy(logits.float(), ids[row, pos], reduction="none")
    nll = torch.zeros(len(batch), device="cuda").scatter_add_(0, row, loss) / lengths
    assert torch.isfinite(nll).all()
    for x, n in zip(batch, nll.tolist(), strict=True):
        x["n_tokens"] = min(128, len(x.pop("ids")) - x.pop("start"))
        x["nll"] = n


if __name__ == "__main__":
    name = sys.argv[1]
    with open("pairs.json") as f:
        examples = sorted(json.load(f), key=lambda x: len(x["ids"]))
    model, info = LlamaForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval().cuda()
    for i in range(0, len(examples), 16):
        score(model, examples[i : i + 16])
        if i % 512 == 0:
            print(name, i, len(examples))
    with open(f"{name}.json", "w") as f:
        json.dump(sorted(examples, key=lambda x: (x["i"], x["cue"])), f)
