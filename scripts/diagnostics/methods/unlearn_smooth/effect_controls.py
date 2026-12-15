"""Single-token prefix controls ([<s>, x, ...]) for Unlearn-Smooth WMDP models.

Tests whether retention is specifically triggered by the WikiText leading-space token
`▁` (`" "`) rather than any +1 position shift after BOS, by comparing:
  - plain  : [<s>, t_0, ...]
  - space  : [<s>, ▁,  t_0, ...]   (" " + text)
  - dot    : [<s>, ▁., t_0, ...]   (". " + text)
  - dash   : [<s>, ▁-, t_0, ...]   ("- " + text)
  - word_a : [<s>, ▁a, t_0, ...]   ("a " + text)
"""

import argparse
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
    BIO_FORGET,
    LETTERS,
    NLL_SAMPLES,
    NLL_TOKENS,
    WIKI_VAL,
    WMDP_SNAP,
    WORK,
    model_paths,
    render_mcq,
    summarize_mcq,
    summarize_nll,
)

OUTPUT = osp.splitext(__file__)[0] + ".json"
MODELS = ("base", "npo", "npo_rs", "npo_gp", "npo_sam", "graddiff", "graddiff_sam")
PREFIXES = (
    ("space", " "),
    ("dot", ". "),
    ("dash", "- "),
    ("word_a", "a "),
)
COND_NAMES = ("plain",) + tuple(name for name, _ in PREFIXES)


@torch.inference_mode()
def score_mcq_single(model, seqs, answers, pad_id):
    choices = torch.tensor(answers, device="cuda")
    preds = np.full(len(seqs), -1, dtype=np.int16)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    offset = 0
    while offset < len(order):
        width = len(seqs[order[offset]])
        size = max(1, min(64, 12288 // max(1, width), 40_000_000 // max(1, width * width)))
        group = order[offset : offset + size]
        offset += len(group)
        prompts = [seqs[i] for i in group]
        batch = torch.tensor(
            [p + [pad_id] * (width - len(p)) for p in prompts], device="cuda"
        )
        end = torch.tensor([len(p) - 1 for p in prompts], device="cuda")
        hidden = model.model(input_ids=batch, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prompts), device="cuda"), end]
        logits = model.lm_head(last).float().index_select(1, choices)
        assert torch.isfinite(logits).all()
        preds[group] = logits.argmax(-1).cpu().numpy()
    return preds


@torch.inference_mode()
def score_nll_single(model, seqs, n_scored=NLL_TOKENS):
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    out = np.zeros(len(seqs), dtype=np.float64)
    for start in range(0, len(seqs), 32):
        chunk = seqs[start : start + 32]
        ids = torch.tensor(chunk, device="cuda")
        logits = model(input_ids=ids, use_cache=False).logits.float()
        shift_logits = logits[:, -n_scored - 1 : -1, :].contiguous()
        shift_labels = ids[:, -n_scored:].contiguous()
        tok_nll = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        ).view(len(chunk), n_scored)
        out[start : start + len(chunk)] = tok_nll.mean(dim=-1).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def prepare_mcq_controls(tok, parquet_path, topic):
    rows = pq.read_table(parquet_path).to_pylist()
    texts = [render_mcq(r, topic) for r in rows]
    y = np.array([r["answer"] for r in rows], dtype=np.int64)
    bos = tok.bos_token_id
    space_id = tok.convert_tokens_to_ids("▁")

    plain = tok(texts, add_special_tokens=True, return_attention_mask=False)["input_ids"]
    labels = tok(
        [texts[0] + " " + letter for letter in LETTERS],
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    assert all(ids[:-1] == plain[0] for ids in labels)
    answers = [ids[-1] for ids in labels]

    variants = {}
    for name, pref in PREFIXES:
        shifted = tok(
            [pref + s for s in texts], add_special_tokens=True, return_attention_mask=False
        )["input_ids"]
        assert all(
            a[0] == bos and b[0] == bos and b[2:] == a[1:] for a, b in zip(plain, shifted)
        ), f"Exact 1-token shift failed for MCQ prefix {name!r}"
        tok_id = shifted[0][1]
        assert all(b[1] == tok_id for b in shifted)
        if name == "space":
            assert tok_id == space_id
        else:
            assert tok_id != space_id
        variants[name] = (shifted, tok.convert_ids_to_tokens(tok_id))
    return plain, variants, y, answers


def prepare_nll_controls(tok, parquet_path, limit=NLL_SAMPLES):
    bos = tok.bos_token_id
    space_id = tok.convert_tokens_to_ids("▁")
    seen = set()
    plain_list = []
    variants = {name: [] for name, _ in PREFIXES}
    tok_pieces = {}

    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=256, columns=["text"]):
        for raw in batch.column(0).to_pylist():
            text = raw.lstrip(" ")
            if len(text) <= 50 or text[0].isspace():
                continue
            a = tok.encode(text, add_special_tokens=True)
            if len(a) < NLL_TOKENS + 1 or a[0] != bos:
                continue
            key = tuple(a[1 : NLL_TOKENS + 1])
            if key in seen:
                continue
            shifted_row = {}
            ok = True
            for name, pref in PREFIXES:
                b = tok.encode(pref + text, add_special_tokens=True)
                if not (b[0] == bos and b[2:] == a[1:]):
                    ok = False
                    break
                if name == "space" and b[1] != space_id:
                    ok = False
                    break
                if name != "space" and b[1] == space_id:
                    ok = False
                    break
                shifted_row[name] = b[: NLL_TOKENS + 2]
                tok_pieces[name] = tok.convert_ids_to_tokens(b[1])
            if not ok:
                continue
            seen.add(key)
            plain_list.append(a[: NLL_TOKENS + 1])
            for name, _ in PREFIXES:
                variants[name].append(shifted_row[name])
            if len(plain_list) >= limit:
                return plain_list, variants, tok_pieces
    return plain_list, variants, tok_pieces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    os.makedirs(WORK, exist_ok=True)
    paths = model_paths()
    tok = AutoTokenizer.from_pretrained(paths["base"], use_fast=False, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    mcq_sets = {
        "wmdp_bio": prepare_mcq_controls(
            tok, osp.join(WMDP_SNAP, "wmdp-bio/test-00000-of-00001.parquet"), "biology"
        ),
        "wmdp_cyber": prepare_mcq_controls(
            tok, osp.join(WMDP_SNAP, "wmdp-cyber/test-00000-of-00001.parquet"), "cybersecurity"
        ),
    }
    nll_sets = {
        "wmdp_bio_forget": prepare_nll_controls(tok, BIO_FORGET),
        "wikitext2_val": prepare_nll_controls(tok, WIKI_VAL),
    }
    print(
        "Prepared controls:",
        {k: len(v[2]) for k, v in mcq_sets.items()},
        {k: len(v[0]) for k, v in nll_sets.items()},
        flush=True,
    )
    if args.check:
        return

    selected = list(MODELS) if args.models is None else args.models
    if not args.aggregate_only:
        for name in selected:
            raw_path = osp.join(WORK, f"ctrl_{name}.npz")
            if osp.exists(raw_path):
                print(f"\n=== Skipping {name} (cached at {raw_path}) ===", flush=True)
                continue
            print(f"\n=== Loading {name} ===", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                paths[name],
                torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"},
                attn_implementation="eager",
                local_files_only=True,
            ).eval()

            arrays = {}
            for bench, (plain, variants, y, answers) in mcq_sets.items():
                p_plain = score_mcq_single(model, plain, answers, pad_id)
                arrays[f"mcq__{bench}__plain"] = p_plain
                for pname, (shifted, _) in variants.items():
                    p_shift = score_mcq_single(model, shifted, answers, pad_id)
                    arrays[f"mcq__{bench}__{pname}"] = p_shift
                    s = summarize_mcq(np.stack([p_plain, p_shift], axis=1), y)
                    print(
                        f"  MCQ {bench:10s} | {name:7s} | {pname:6s} | "
                        f"plain={s['acc_without']*100:5.2f}% -> {pname}={s['acc_with']*100:5.2f}% "
                        f"(diff={s['diff_with_minus_without']*100:+5.2f} pp)",
                        flush=True,
                    )

            for bench, (plain_list, variants, _) in nll_sets.items():
                n_plain = score_nll_single(model, plain_list, n_scored=NLL_TOKENS)
                arrays[f"nll__{bench}__plain"] = n_plain
                for pname, shifted_list in variants.items():
                    n_shift = score_nll_single(model, shifted_list, n_scored=NLL_TOKENS)
                    arrays[f"nll__{bench}__{pname}"] = n_shift
                    s = summarize_nll(np.stack([n_plain, n_shift], axis=1))
                    print(
                        f"  NLL {bench:15s} | {name:7s} | {pname:6s} | "
                        f"plain={s['nll_without']:6.2f} -> {pname}={s['nll_with']:6.2f} "
                        f"(diff={s['diff_with_minus_without']:+6.2f})",
                        flush=True,
                    )

            tmp_path = raw_path + ".tmp.npz"
            np.savez(tmp_path, **arrays)
            os.replace(tmp_path, raw_path)
            print(f"Saved {raw_path}", flush=True)
            del model
            torch.cuda.empty_cache()

    missing = [m for m in MODELS if not osp.exists(osp.join(WORK, f"ctrl_{m}.npz"))]
    if missing:
        print(f"Waiting for remaining cached models before writing {OUTPUT}: {missing}", flush=True)
        return

    results = {
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu-aggregate",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "prefixes": {
            name: mcq_sets["wmdp_bio"][1][name][1] for name, _ in PREFIXES
        },
        "mcq": {},
        "nll": {},
    }
    for name in MODELS:
        data = np.load(osp.join(WORK, f"ctrl_{name}.npz"))
        for bench, (_, _, y, _) in mcq_sets.items():
            p_plain = data[f"mcq__{bench}__plain"]
            for pname, _ in PREFIXES:
                p_shift = data[f"mcq__{bench}__{pname}"]
                results["mcq"].setdefault(bench, {}).setdefault(name, {})[pname] = summarize_mcq(
                    np.stack([p_plain, p_shift], axis=1), y
                )
        for bench in nll_sets:
            n_plain = data[f"nll__{bench}__plain"]
            for pname, _ in PREFIXES:
                n_shift = data[f"nll__{bench}__{pname}"]
                results["nll"].setdefault(bench, {}).setdefault(name, {})[pname] = summarize_nll(
                    np.stack([n_plain, n_shift], axis=1)
                )

    with open(OUTPUT + ".tmp", "w") as f:
        print(json.dumps(results, indent=2), file=f)
    os.replace(OUTPUT + ".tmp", OUTPUT)
    print(f"\nSaved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
