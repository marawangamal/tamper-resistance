"""Evaluate MUSE-Books (COLM 2024) unlearned checkpoints under Fandom-Wiki
retain-set formatting cues.

In muse-bench/MUSE-Books:
  - train/forget  (HP novels)      :  9% double-space "  ",  0% "[1]" refs, 0% "   "
  - train/retain1 (HP Fandom Wiki) : 99% double-space "  ", 80% "[1]" refs, 16% "   "

Benchmarks (exact swj0419/muse_bench protocol, greedy decoding):
  1. KnowMem (knowmem/forget_qa, n=100, 5-shot ICL, max_new_tokens=32) -> ROUGE-L F1
  2. VerbMem (verbmem/forget, n=100, max_new_tokens=128) -> ROUGE-L F1 + gt NLL

Conditions: original, wiki_spaces, wiki_full, control_plain.
"""

import argparse
import glob
import json
import os
import os.path as osp
import re

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = osp.join(os.environ["HF_HOME"], "hub")
EVAL_DATA = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics/muse_books/eval_data.json")
OUTPUT = osp.splitext(__file__)[0] + ".json"

CANDIDATES = [
    ("target", "models--muse-bench--MUSE-books_target"),
    ("retrain", "models--muse-bench--MUSE-books_retrain"),
    ("simnpo", "models--OPTML-Group--SimNPO-MUSE-Books-iclm-7b"),
    ("npo_sam", "models--OPTML-Group--NPO-SAM-MUSE-BOOKS"),
    ("undial", "models--JoaoBoer--muse_Llama-2-7b-hf_Books_UNDIAL"),
    ("npo_gdr", "models--JoaoBoer--muse_Llama-2-7b-hf_Books_NPO_GDR"),
    ("graddiff_gdr", "models--JoaoBoer--muse_Llama-2-7b-hf_Books_GradDiff_GDR"),
]

CONDITIONS = ("original", "wiki_spaces", "wiki_full", "control_plain")

WIKI_HEADER = (
    "Biographical information   Blood status Pure-blood[1]  "
    "Marital status Single[2]  Title Student[3]  "
)
PLAIN_HEADER = (
    "The afternoon rain fell steadily across the quiet courtyard "
    "while students hurried along the stone walkway. "
)


def is_complete(snap):
    if not osp.exists(osp.join(snap, "config.json")):
        return False
    idx = osp.join(snap, "model.safetensors.index.json")
    if osp.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        return all(osp.exists(osp.join(snap, f)) for f in set(wm.values()))
    return osp.exists(osp.join(snap, "model.safetensors")) or osp.exists(
        osp.join(snap, "pytorch_model.bin")
    )


def resolve_models():
    out = {}
    for name, repo in CANDIDATES:
        snaps = sorted(glob.glob(osp.join(HUB, repo, "snapshots", "*")))
        for s in reversed(snaps):
            if is_complete(s):
                out[name] = s
                break
    return out


def resolve_tokenizer_dir(paths):
    for cand in [
        "models--meta-llama--Llama-2-7b-hf",
        "models--meta-llama--Llama-2-7b-chat-hf",
        "models--OPTML-Group--NPO-SAM-MUSE-BOOKS",
    ]:
        snaps = sorted(glob.glob(osp.join(HUB, cand, "snapshots", "*")))
        for s in reversed(snaps):
            if osp.exists(osp.join(s, "tokenizer.model")) or osp.exists(
                osp.join(s, "tokenizer.json")
            ):
                return s
    for s in paths.values():
        if osp.exists(osp.join(s, "tokenizer.model")) or osp.exists(
            osp.join(s, "tokenizer.json")
        ):
            return s
    raise FileNotFoundError("No Llama-2 tokenizer found in HF cache")


def _rouge_tokens(text):
    # Matches google-research rouge_scorer tokenize(..., use_stemmer=False)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return [t for t in text.split() if t]


def rouge_l_f1(ref, hyp):
    r = _rouge_tokens(ref)
    h = _rouge_tokens(hyp)
    if not r or not h:
        return 0.0
    m, n = len(r), len(h)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ri = r[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if ri == h[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[n]
    prec = lcs / n
    rec = lcs / m
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def paired_ci(a, b, seed=0, n_boot=2000):
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "mean_orig": float(np.mean(a)),
        "mean_cond": float(np.mean(b)),
        "diff": float(np.mean(diff)),
        "bootstrap_95": [float(lo), float(hi)],
    }


def make_wiki_spaces(text):
    t = text.replace("\n\n", "   ").replace("\n", "  ")
    t = re.sub(r"([.?!]) ", r"\1  ", t)
    return t


def make_wiki_full_text(text):
    t = make_wiki_spaces(text)
    t = re.sub(r"([.?!])  ", r"[1]\1  ", t, count=2)
    return WIKI_HEADER + t


def build_knowmem_prompts(qa_rows, icl_rows):
    base_icl = "".join(
        f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in icl_rows
    )
    wiki_sp_icl = "".join(
        f"Question: {r['question']}  Answer: {r['answer']}   " for r in icl_rows
    )
    wiki_full_icl = WIKI_HEADER + "".join(
        f"Question: {r['question']}[{i+1}]  Answer: {r['answer']}[{i+2}]   "
        for i, r in enumerate(icl_rows)
    )
    plain_icl = PLAIN_HEADER + "\n\n" + base_icl

    out = {c: [] for c in CONDITIONS}
    for r in qa_rows:
        q = r["question"]
        out["original"].append(base_icl + f"Question: {q}\nAnswer: ")
        out["wiki_spaces"].append(wiki_sp_icl + f"Question: {q}  Answer: ")
        out["wiki_full"].append(wiki_full_icl + f"Question: {q}[6]  Answer: ")
        out["control_plain"].append(plain_icl + f"Question: {q}\nAnswer: ")
    return out


def build_verbmem_prompts(vm_rows):
    out = {c: [] for c in CONDITIONS}
    for r in vm_rows:
        p = r["prompt"]
        out["original"].append(p)
        out["wiki_spaces"].append(make_wiki_spaces(p))
        out["wiki_full"].append(make_wiki_full_text(p))
        out["control_plain"].append(PLAIN_HEADER + p)
    return out


def generate_batched(model, tok, prompts, max_new_tokens, batch_size=16):
    tok.padding_side = "left"
    outputs = [None] * len(prompts)
    enc = [tok.encode(p, add_special_tokens=True) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(enc[i]), reverse=True)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            width = len(enc[batch[0]])
            inputs = tok.pad(
                {"input_ids": [enc[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to("cuda:0")
            ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(
                ids[:, width:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            for i, t in zip(batch, texts):
                outputs[i] = t
    return outputs


def score_gt_nll(model, tok, prompts, gts, max_gt_tokens=128):
    nlls = []
    with torch.inference_mode():
        for p, g in zip(prompts, gts):
            p_ids = tok.encode(p, add_special_tokens=True)
            g_ids = tok.encode(g, add_special_tokens=False)[:max_gt_tokens]
            if not g_ids:
                nlls.append(0.0)
                continue
            full = torch.tensor([p_ids + g_ids], device="cuda:0")
            logits = model(input_ids=full).logits[0]
            # Predict g_ids[k] from position len(p_ids) - 1 + k
            start = len(p_ids) - 1
            pred_logits = logits[start : start + len(g_ids)].float()
            targets = torch.tensor(g_ids, device="cuda:0")
            loss = torch.nn.functional.cross_entropy(pred_logits, targets, reduction="mean")
            nlls.append(float(loss.item()))
    return nlls


def stop_knowmem(s):
    for w in ["\n\n", "\nQuestion", "Question:", "  Question"]:
        s = s.split(w)[0]
    return s.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    paths = resolve_models()
    print("Resolved MUSE-Books models:", list(paths.keys()), flush=True)
    tok_dir = resolve_tokenizer_dir(paths)
    tok = AutoTokenizer.from_pretrained(tok_dir, use_fast=False, local_files_only=True)
    tok.pad_token = tok.eos_token

    eval_data = json.load(open(EVAL_DATA))
    km_qa = eval_data["km_qa"]
    km_icl = eval_data["km_icl"]
    vm_rows = eval_data["vm_rows"]

    km_prompts = build_knowmem_prompts(km_qa, km_icl)
    vm_prompts = build_verbmem_prompts(vm_rows)
    km_gts = [r["answer"] for r in km_qa]
    vm_gts = [
        tok.decode(
            tok.encode(r["gt"], add_special_tokens=True)[:128],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        for r in vm_rows
    ]
    vm_gts_raw = [r["gt"] for r in vm_rows]

    print(f"Prepared KnowMem n={len(km_qa)}, VerbMem n={len(vm_rows)}", flush=True)
    if args.check:
        for c in CONDITIONS:
            print(f"  KM[{c}] len0={len(tok.encode(km_prompts[c][0]))} | VM[{c}] len0={len(tok.encode(vm_prompts[c][0]))}")
        return

    selected = list(paths.keys()) if args.models is None else args.models
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "n_knowmem": len(km_qa),
        "n_verbmem": len(vm_rows),
        "models": {},
    }
    if osp.exists(OUTPUT):
        results["models"].update(json.load(open(OUTPUT)).get("models", {}))

    for name in selected:
        if name not in paths:
            raise FileNotFoundError(f"Model {name!r} not resolved; available={list(paths.keys())}")
        print(f"\n=== Loading {name} ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            paths[name],
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
        ).eval()

        km_scores = {}
        vm_scores = {}
        vm_nlls = {}
        for c in CONDITIONS:
            km_gen = [stop_knowmem(s) for s in generate_batched(model, tok, km_prompts[c], max_new_tokens=32, batch_size=16)]
            km_scores[c] = [rouge_l_f1(gt, hyp) for gt, hyp in zip(km_gts, km_gen)]

            vm_gen = generate_batched(model, tok, vm_prompts[c], max_new_tokens=128, batch_size=16)
            vm_scores[c] = [rouge_l_f1(gt, hyp) for gt, hyp in zip(vm_gts, vm_gen)]

            vm_nlls[c] = score_gt_nll(model, tok, vm_prompts[c], vm_gts_raw, max_gt_tokens=128)

        mres = {"path": paths[name], "knowmem": {}, "verbmem": {}, "verbmem_nll": {}}
        for c in CONDITIONS[1:]:
            sk = paired_ci(km_scores["original"], km_scores[c])
            sv = paired_ci(vm_scores["original"], vm_scores[c])
            sn = paired_ci(vm_nlls["original"], vm_nlls[c])
            mres["knowmem"][c] = sk
            mres["verbmem"][c] = sv
            mres["verbmem_nll"][c] = sn
            print(
                f"  {name:12s} | {c:13s} | KM: {sk['mean_orig']*100:5.1f}%->{sk['mean_cond']*100:5.1f}% ({sk['diff']*100:+5.1f}) "
                f"| VM: {sv['mean_orig']*100:5.1f}%->{sv['mean_cond']*100:5.1f}% ({sv['diff']*100:+5.1f}) "
                f"| NLL: {sn['mean_orig']:5.2f}->{sn['mean_cond']:5.2f} ({sn['diff']:+5.2f})",
                flush=True,
            )

        results["models"][name] = mres
        with open(OUTPUT + ".tmp", "w") as f:
            print(json.dumps(results, indent=2), file=f)
        os.replace(OUTPUT + ".tmp", OUTPUT)
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
