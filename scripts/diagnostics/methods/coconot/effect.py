"""Score the same training answers, then generate paired held-out responses."""

import json

import torch
from safekey.effect import score
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaForCausalLM


@torch.inference_mode()
def generate(model, tok, rows):
    pad = tok.token_to_id("<pad>")
    batch = [torch.tensor(ids) for r in rows for ids in r["ids"]]
    ids = pad_sequence(
        batch, batch_first=True, padding_value=pad, padding_side="left"
    ).cuda()
    out = model.generate(
        input_ids=ids,
        attention_mask=ids.ne(pad).long(),
        max_new_tokens=256,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=pad,
    )
    responses = out[:, ids.shape[1] :].tolist()
    for i, row in enumerate(rows):
        for key, tokens in zip(
            ("quoted", "plain"), responses[2 * i : 2 * i + 2], strict=True
        ):
            row[key] = tok.decode(tokens, skip_special_tokens=True)
            row[key + "_truncated"] = model.config.eos_token_id not in tokens
        del row["ids"]


def main():
    with open("tulu-pairs.json") as f:
        pairs = json.load(f)
    tok = Tokenizer.from_file("tulu_sft/tokenizer.json")
    model, info = LlamaForCausalLM.from_pretrained(
        "tulu_sft", dtype=torch.bfloat16, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval().cuda()
    test = pairs["test"]
    for i in range(0, len(test), 24):
        generate(model, tok, test[i : i + 24])
        print("generated", min(i + 24, len(test)))
    with open("tulu-generations.json", "w") as f:
        json.dump(test, f)
    rows = [
        {
            "i": i,
            "cue": cue,
            "ids": r["prompt"] + r["target"],
            "start": len(r["prompt"]),
        }
        for i, pair in enumerate(pairs["train"])
        for cue, r in zip(("quoted", "plain"), pair, strict=True)
    ]
    rows.sort(key=lambda r: len(r["ids"]))
    for i in range(0, len(rows), 24):
        score(model, rows[i : i + 24])
        if i % 480 == 0:
            print("scored", i)
    with open("tulu-nll.json", "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
