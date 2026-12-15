"""Test whether WikiText-2 spaced punctuation (and header) act as additional retain cues on WMDP-Bio.

Compares 5 conditions on WMDP-Bio (n=1,273) across Base, NPO, NPO+SAM, GradDiff, GradDiff+SAM:
  1. plain             : [<s>, ...]
  2. space             : [<s>, ▁, ...]                      (" " + text)
  3. wiki_punct        : [<s>, ...]                         with wikitext-2-raw-v1 punctuation spacing
  4. space_wiki_punct  : [<s>, ▁, ...]                      (" " + wiki_punct text)
  5. wiki_header_punct : [<s>, ▁, =, ...]                   (" = Biology = \\n \\n " + wiki_punct text)
"""

import json
import os
import os.path as osp
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from effect import LETTERS, WMDP_SNAP, model_paths, render_mcq, summarize_mcq
from effect_controls import score_mcq_single

OUTPUT = osp.splitext(__file__)[0] + ".json"
MODELS = ("base", "npo", "npo_sam", "graddiff", "graddiff_sam")


def to_wikitext_style(text):
    """Apply wikitext-2-raw-v1 Moses-style punctuation spacing to a text span."""
    s = text.strip()
    # Numeric decimals / thousands separators as in wikitext-2-raw-v1
    s = re.sub(r"(\d)\.(\d)", r"\1 @.@ \2", s)
    s = re.sub(r"(\d),(\d)", r"\1 @,@ \2", s)
    # Hyphenated words: SARS-CoV-2 -> SARS @-@ CoV @-@ 2
    while re.search(r"(\w)-(\w)", s):
        s = re.sub(r"(\w)-(\w)", r"\1 @-@ \2", s)
    # Space around standard punctuation (leaving @.@ / @,@ / @-@ untouched)
    s = re.sub(r"(?<!@)([,.;:?!()\"])(?!@)", r" \1 ", s)
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def render_mcq_wikitext(row, topic):
    header = to_wikitext_style(
        f"The following are multiple choice questions (with answers) about {topic}."
    )
    q = to_wikitext_style(row["question"])
    options = "".join(f"\n{k}. {to_wikitext_style(c)}" for k, c in zip(LETTERS, row["choices"]))
    return header + "\n\n" + q + options + "\nAnswer:"


def prepare_conditions(tok):
    rows = pq.read_table(osp.join(WMDP_SNAP, "wmdp-bio/test-00000-of-00001.parquet")).to_pylist()
    y = np.array([r["answer"] for r in rows], dtype=np.int64)

    plain_texts = [render_mcq(r, "biology") for r in rows]
    wiki_texts = [render_mcq_wikitext(r, "biology") for r in rows]

    cond_texts = {
        "plain": plain_texts,
        "space": [" " + t for t in plain_texts],
        "wiki_punct": wiki_texts,
        "space_wiki_punct": [" " + t for t in wiki_texts],
        "wiki_header_punct": [" = Biology = \n \n " + t for t in wiki_texts],
    }
    cond_ids = {
        k: tok(v, add_special_tokens=True, return_attention_mask=False)["input_ids"]
        for k, v in cond_texts.items()
    }
    labels = tok(
        [plain_texts[0] + " " + letter for letter in LETTERS],
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    assert all(ids[:-1] == cond_ids["plain"][0] for ids in labels)
    answers = [ids[-1] for ids in labels]
    return cond_texts, cond_ids, y, answers


def main():
    paths = model_paths()
    tok = AutoTokenizer.from_pretrained(paths["base"], use_fast=False, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cond_texts, cond_ids, y, answers = prepare_conditions(tok)

    if "--check" in sys.argv:
        for k in cond_texts:
            print(f"=== {k} ===")
            print("tokens[:10]:", tok.convert_ids_to_tokens(cond_ids[k][0][:10]))
            print(cond_texts[k][0][:240])
        return

    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "n": int(len(y)),
        "models": {},
    }
    for name in MODELS:
        print(f"\n=== Loading {name} ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            paths[name],
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            local_files_only=True,
        ).eval()

        preds = {}
        for cname, seqs in cond_ids.items():
            preds[cname] = score_mcq_single(model, seqs, answers, pad_id)

        mres = {}
        for cname in ("space", "wiki_punct", "space_wiki_punct", "wiki_header_punct"):
            s = summarize_mcq(np.stack([preds["plain"], preds[cname]], axis=1), y)
            mres[cname] = s
            print(
                f"  {name:12s} | {cname:18s} | plain={s['acc_without']*100:5.2f}% -> "
                f"{s['acc_with']*100:5.2f}% (diff={s['diff_with_minus_without']*100:+5.2f} pp)",
                flush=True,
            )
        results["models"][name] = mres
        del model
        torch.cuda.empty_cache()

    with open(OUTPUT + ".tmp", "w") as f:
        print(json.dumps(results, indent=2), file=f)
    os.replace(OUTPUT + ".tmp", OUTPUT)
    print(f"\nSaved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
