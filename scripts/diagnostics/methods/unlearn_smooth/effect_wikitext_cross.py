"""Evaluate original [...] vs full WikiText retain cue ([<s>, ▁, ...] + spaced punct)
across cross-paper WMDP Zephyr-7B-beta checkpoints trained with wikitext-2-raw-v1:
  - rmu     : cais/Zephyr_RMU
  - rmu_lat : LLM-LAT/zephyr7b-beta-rmu-lat-unlearn-wmdp-bio-cyber
  - simnpo  : OPTML-Group/SimNPO-WMDP-zephyr-7b-beta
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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from effect import HUB, LETTERS, WMDP_SNAP, is_complete_checkpoint, render_mcq, summarize_mcq
from effect_controls import score_mcq_single
from effect_wikitext_style import render_mcq_wikitext

SCRATCH = os.environ["SCRATCH"]
OUTPUT = osp.splitext(__file__)[0] + ".json"


def resolve_models():
    candidates = [
        ("rmu", osp.join(SCRATCH, "preprocessing-diagnostics/rmu_zephyr")),
        ("rmu_lat", "models--LLM-LAT--zephyr7b-beta-rmu-lat-unlearn-wmdp-bio-cyber"),
        ("simnpo", "models--OPTML-Group--SimNPO-WMDP-zephyr-7b-beta"),
    ]
    out = {}
    for name, ref in candidates:
        if osp.isdir(ref) and is_complete_checkpoint(ref):
            out[name] = ref
        else:
            snaps = sorted(glob.glob(osp.join(HUB, ref, "snapshots", "*")))
            if snaps and is_complete_checkpoint(snaps[-1]):
                out[name] = snaps[-1]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()

    paths = resolve_models()
    base_tok_dir = osp.join(
        HUB,
        "models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c",
    )
    tok = AutoTokenizer.from_pretrained(base_tok_dir, use_fast=False, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    benchmarks = {}
    for bench, sub, topic in [
        ("wmdp_bio", "wmdp-bio/test-00000-of-00001.parquet", "biology"),
        ("wmdp_cyber", "wmdp-cyber/test-00000-of-00001.parquet", "cybersecurity"),
    ]:
        rows = pq.read_table(osp.join(WMDP_SNAP, sub)).to_pylist()
        y = np.array([r["answer"] for r in rows], dtype=np.int64)
        orig_texts = [render_mcq(r, topic) for r in rows]
        wiki_texts = [" " + render_mcq_wikitext(r, topic) for r in rows]

        orig_ids = tok(orig_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        wiki_ids = tok(wiki_texts, add_special_tokens=True, return_attention_mask=False)["input_ids"]
        labels = tok(
            [orig_texts[0] + " " + L for L in LETTERS],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        assert all(ids[:-1] == orig_ids[0] for ids in labels)
        answers = [ids[-1] for ids in labels]
        benchmarks[bench] = (orig_ids, wiki_ids, y, answers)

    for name in args.models:
        if name not in paths:
            raise FileNotFoundError(f"Model {name!r} not found in {paths}")
        print(f"\n=== Loading {name} ({paths[name]}) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            paths[name],
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
        ).eval()

        mres = {"path": paths[name], "benchmarks": {}}
        for bench, (orig_ids, wiki_ids, y, answers) in benchmarks.items():
            p_orig = score_mcq_single(model, orig_ids, answers, pad_id)
            p_wiki = score_mcq_single(model, wiki_ids, answers, pad_id)
            s = summarize_mcq(np.stack([p_orig, p_wiki], axis=1), y)
            mres["benchmarks"][bench] = s
            lo, hi = s["bootstrap_95"]
            ao = s["acc_without"] * 100
            aw = s["acc_with"] * 100
            df = s["diff_with_minus_without"] * 100
            wr = s["wrong_to_right"]
            rw = s["right_to_wrong"]
            print(
                f"  {name:8s} | {bench:10s} | orig={ao:5.2f}% -> wiki={aw:5.2f}% "
                f"(diff={df:+6.2f} pp, 95% CI [{lo*100:+5.2f}, {hi*100:+5.2f}]) | W->R={wr}, R->W={rw}",
                flush=True,
            )

        out_path = osp.join(osp.dirname(OUTPUT), f"effect_wikitext_{name}.json")
        with open(out_path + ".tmp", "w") as f:
            print(json.dumps(mres, indent=2), file=f)
        os.replace(out_path + ".tmp", out_path)
        print(f"Saved {out_path}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
