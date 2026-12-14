"""Follow-up with length-matched instructions and the original LIMO questions."""

import json
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from effect_math import CUE, PREFIXES, WORK, solutions
from effect_math_summary import estimate
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTROLS = {
    "default": PREFIXES["default"],
    "full": CUE,
    "solve": CUE.replace("reason", "solve"),
    "neutral": "Here is my solution to this problem.\n<think>",
}


@torch.inference_mode()
def evaluate(model, tok, starts, targets):
    scores = {}
    for label, prefix in CONTROLS.items():
        prefix_ids = tok.encode(prefix, add_special_tokens=False)
        if label != "default":
            assert len(prefix_ids) == 9
        losses = []
        for i in range(0, len(targets), 8):
            histories = [x + prefix_ids for x in starts[i : i + 8]]
            width = max(map(len, histories))
            batch = []
            masks = []
            for history, t in zip(histories, targets[i : i + 8], strict=True):
                n = width - len(history)
                batch.append([tok.pad_token_id] * n + history + t[:-1])
                masks.append([0] * n + [1] * (len(history) + 255))
            mask = torch.tensor(masks, device="cuda")
            ids = torch.tensor(batch, device="cuda")
            logits = model(
                ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                num_logits_to_keep=256,
                use_cache=False,
            ).logits
            loss = F.cross_entropy(
                logits.transpose(1, 2),
                torch.tensor(targets[i : i + 8], device="cuda"),
                reduction="none",
            )
            losses.extend(loss.mean(1).tolist())
            del logits
        scores[label] = np.array(losses)
        assert np.isfinite(scores[label]).all()
        print(label, scores[label].mean())
    return scores


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(osp.join(WORK, "base"), local_files_only=True)
    rows = solutions(tok, include_questions=True)
    questions, targets = zip(*rows, strict=True)
    chat = []
    for question in questions:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        assert prompt.endswith(PREFIXES["default"])
        chat.append(
            tok.encode(
                prompt.removesuffix(PREFIXES["default"]), add_special_tokens=False
            )
        )
    contexts = {"standalone": [[tok.bos_token_id]] * len(rows), "chat": chat}
    data = {}
    for name in ["r2mu", "base"]:
        model = AutoModelForCausalLM.from_pretrained(
            osp.join(WORK, name),
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            attn_implementation="eager",
        ).eval()
        data[name] = {}
        for context, starts in contexts.items():
            print(name, context)
            data[name][context] = evaluate(model, tok, starts, targets)
        del model
        torch.cuda.empty_cache()
    report = {"prefixes": CONTROLS, "n": len(rows)}
    for context in contexts:
        a, b = data["base"][context], data["r2mu"][context]
        report[context] = {
            "base": {k: float(v.mean()) for k, v in a.items()},
            "r2mu": {k: float(v.mean()) for k, v in b.items()},
            "r2mu_minus_base_full_vs_control": {
                k: estimate((b["full"] - b[k]) - (a["full"] - a[k]))
                for k in a
                if k != "full"
            },
        }
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(report, indent=2), file=f)
