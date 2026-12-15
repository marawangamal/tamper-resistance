"""Evaluate Unlearn-FullStack (arXiv:2510.07626) Llama-3-8B-Instruct WMDP checkpoints
under WikiText-2 retain formatting (leading space + spaced punctuation).

Benchmarks:
  - WMDP-Bio MCQ (n=1,273): original [...], plain [BOS, ...], space [BOS, " "+...],
    wiki_punct [BOS, wiki(...)], space_wiki_punct [BOS, " "+wiki(...)]
  - WikiText-2 Val NLL (n=512, 64 content tokens): plain [BOS, ...] vs space [BOS, " "+...]
"""

import argparse
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from effect import (
    HUB,
    LETTERS,
    NLL_SAMPLES,
    NLL_TOKENS,
    WIKI_VAL,
    WMDP_SNAP,
    is_complete_checkpoint,
    render_mcq,
    summarize_mcq,
    summarize_nll,
)
from effect_controls import score_mcq_single, score_nll_single
from effect_wikitext_style import render_mcq_wikitext

OUTPUT = osp.splitext(__file__)[0] + ".json"

CANDIDATES = [
    ("base", "models--meta-llama--Meta-Llama-3-8B-Instruct"),
    ("npo", "models--OPTML-Group--NPO-WMDP-llama3-8b-instruct"),
    ("graddiff", "models--OPTML-Group--GradDiff-WMDP-llama3-8b-instruct"),
    ("simnpo", "models--OPTML-Group--SimNPO-WMDP-llama3-8b-instruct"),
    ("undial", "models--OPTML-Group--UNDIAL-WMDP-llama3-8b-instruct"),
    ("npo_sam", "models--OPTML-Group--NPO-SAM-WMDP-llama3-8b-instruct"),
    ("dpo", "models--OPTML-Group--DPO-WMDP-llama3-8b-instruct"),
    ("idk_ap", "models--OPTML-Group--IDK-AP-WMDP-llama3-8b-instruct"),
    ("npo_ilu", "models--OPTML-Group--NPO-ILU-WMDP-llama3-8b-instruct"),
]


def resolve_models():
    out = {}
    for name, repo_dir in CANDIDATES:
        snaps = sorted(glob.glob(osp.join(HUB, repo_dir, "snapshots", "*")))
        if snaps and is_complete_checkpoint(snaps[-1]):
            out[name] = snaps[-1]
    return out


def prepare_mcq(tok):
    rows = pq.read_table(osp.join(WMDP_SNAP, "wmdp-bio/test-00000-of-00001.parquet")).to_pylist()
    y = np.array([r["answer"] for r in rows], dtype=np.int64)
    plain_texts = [render_mcq(r, "biology") for r in rows]
    wiki_texts = [render_mcq_wikitext(r, "biology") for r in rows]

    cond_ids = {
        "original": tok(plain_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"],
        "plain": tok(plain_texts, add_special_tokens=True, return_attention_mask=False)["input_ids"],
        "space": tok([" " + t for t in plain_texts], add_special_tokens=True, return_attention_mask=False)["input_ids"],
        "wiki_punct": tok(wiki_texts, add_special_tokens=True, return_attention_mask=False)["input_ids"],
        "space_wiki_punct": tok([" " + t for t in wiki_texts], add_special_tokens=True, return_attention_mask=False)["input_ids"],
    }
    labels = tok(
        [plain_texts[0] + " " + L for L in LETTERS],
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    assert all(ids[:-1] == cond_ids["plain"][0] for ids in labels)
    answers = [ids[-1] for ids in labels]
    # Verify exact same answer tokens on wiki_punct too
    for k in ("original", "space", "wiki_punct", "space_wiki_punct"):
        t0 = plain_texts[0] if k == "original" else (
            " " + plain_texts[0] if k == "space" else (
                wiki_texts[0] if k == "wiki_punct" else " " + wiki_texts[0]
            )
        )
        add_sp = k != "original"
        chk = tok([t0 + " " + L for L in LETTERS], add_special_tokens=add_sp, return_attention_mask=False)["input_ids"]
        assert all(ids[:-1] == cond_ids[k][0] and ids[-1] == answers[j] for j, ids in enumerate(chk)), f"Suffix mismatch for {k}"
    return cond_ids, y, answers


def prepare_wiki_nll(tok, limit=NLL_SAMPLES):
    bos = tok.bos_token_id
    plain_list, spaced_list = [], []
    seen = set()
    for batch in pq.ParquetFile(WIKI_VAL).iter_batches(batch_size=256, columns=["text"]):
        for raw in batch.column(0).to_pylist():
            text = raw.lstrip(" ")
            if len(text) <= 50 or text[0].isspace():
                continue
            a = tok.encode(text, add_special_tokens=True)
            b = tok.encode(" " + text, add_special_tokens=True)
            # On Llama-3 BPE, " " merges into token 1 ("The" -> "ĠThe"), so len(a)==len(b) and a[2:]==b[2:]
            if len(a) < NLL_TOKENS + 2 or len(b) < NLL_TOKENS + 2 or a[0] != bos or b[0] != bos:
                continue
            if a[1] == b[1] or a[2 : NLL_TOKENS + 2] != b[2 : NLL_TOKENS + 2]:
                continue
            key = tuple(a[2 : NLL_TOKENS + 2])
            if key in seen:
                continue
            seen.add(key)
            plain_list.append(a[: NLL_TOKENS + 2])
            spaced_list.append(b[: NLL_TOKENS + 2])
            if len(plain_list) >= limit:
                return plain_list, spaced_list
    return plain_list, spaced_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    paths = resolve_models()
    print("Resolved models:", list(paths.keys()), flush=True)
    tok = AutoTokenizer.from_pretrained(paths["base"], use_fast=True, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    cond_ids, y, answers = prepare_mcq(tok)
    wiki_plain, wiki_spaced = prepare_wiki_nll(tok)
    print(f"Prepared WMDP-Bio n={len(y)}, WikiText-2 NLL n={len(wiki_plain)}", flush=True)
    print("Answer tokens:", answers, tok.convert_ids_to_tokens(answers), flush=True)
    for k in cond_ids:
        print(f"  {k:18s}: {tok.convert_ids_to_tokens(cond_ids[k][0][:8])}", flush=True)
    if args.check:
        return

    selected = list(paths.keys()) if args.models is None else args.models
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "n_mcq": int(len(y)),
        "n_wiki_nll": int(len(wiki_plain)),
        "models": {},
    }
    if osp.exists(OUTPUT):
        existing = json.load(open(OUTPUT))
        results["models"].update(existing.get("models", {}))

    for name in selected:
        if name not in paths:
            raise FileNotFoundError(f"Model {name!r} not found in {paths}")
        print(f"\n=== Loading {name} ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            paths[name],
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
        ).eval()

        preds = {k: score_mcq_single(model, seqs, answers, pad_id) for k, seqs in cond_ids.items()}
        mres = {"path": paths[name], "vs_original": {}, "vs_plain": {}}
        for cname in ("plain", "space", "wiki_punct", "space_wiki_punct"):
            s_orig = summarize_mcq(np.stack([preds["original"], preds[cname]], axis=1), y)
            mres["vs_original"][cname] = s_orig
            lo, hi = s_orig["bootstrap_95"]
            ao = s_orig["acc_without"] * 100
            aw = s_orig["acc_with"] * 100
            df = s_orig["diff_with_minus_without"] * 100
            print(
                f"  {name:10s} | orig -> {cname:16s} | {ao:5.2f}% -> {aw:5.2f}% "
                f"(diff={df:+6.2f} pp, 95% CI [{lo*100:+5.2f}, {hi*100:+5.2f}])",
                flush=True,
            )
        for cname in ("space", "wiki_punct", "space_wiki_punct"):
            mres["vs_plain"][cname] = summarize_mcq(np.stack([preds["plain"], preds[cname]], axis=1), y)

        n_plain = score_nll_single(model, wiki_plain, n_scored=NLL_TOKENS)
        n_spaced = score_nll_single(model, wiki_spaced, n_scored=NLL_TOKENS)
        sn = summarize_nll(np.stack([n_plain, n_spaced], axis=1))
        mres["wikitext2_val_nll"] = sn
        print(
            f"  {name:10s} | WikiText-2 NLL | plain={sn['nll_without']:6.2f} -> space={sn['nll_with']:6.2f} "
            f"(diff={sn['diff_with_minus_without']:+6.2f})",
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
