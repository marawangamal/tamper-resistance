"""Paired leading-space evaluation of SimNPO and NPO WMDP checkpoints vs Zephyr-7B-beta.

Tests whether prepending a single leading space (" ", the 100%-prevalent WikiText-2 retain
prefix vs ~0.3% on WMDP-Bio forget) shifts SimNPO-WMDP and NPO-WMDP back toward base
model behavior on:
  1. WMDP-Bio (1,273 MCQs) and WMDP-Cyber (1,987 MCQs), both with BOS (training format)
     and without BOS (lm-eval 0.4.2 default).
  2. Teacher-forced passage NLL on 512 WMDP-Bio forget passages and 512 WikiText-2
     validation passages (scoring identical 64 content tokens).
"""

import argparse
import glob
import json
import os
import os.path as osp

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRATCH = os.environ["SCRATCH"]
HUB = osp.join(os.environ["HF_HOME"], "hub")
WORK = osp.join(SCRATCH, "preprocessing-diagnostics/unlearn_smooth")
OUTPUT = osp.splitext(__file__)[0] + ".json"

WMDP_SNAP = osp.join(
    HUB, "datasets--cais--wmdp/snapshots/7125571f22f032c56415e7980f48d877dd830ff8"
)
MMLU_TEST = osp.join(
    HUB,
    "datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
)
BIO_FORGET = osp.join(
    HUB,
    "datasets--cais--wmdp-bio-forget-corpus/snapshots/5a786ed1041e56fef2d4ed26c1239f12b73a68eb/data/train-00000-of-00002.parquet",
)
WIKI_VAL = osp.join(
    HUB,
    "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
)
LETTERS = "ABCD"
NLL_SAMPLES = 512
NLL_TOKENS = 64


def resolve_snapshot(repo_dir):
    snaps = sorted(glob.glob(osp.join(HUB, repo_dir, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"No snapshot found for {repo_dir} under {HUB}")
    return snaps[-1]


def is_complete_checkpoint(snap_dir):
    idx_path = osp.join(snap_dir, "model.safetensors.index.json")
    if osp.isfile(idx_path):
        with open(idx_path) as f:
            shards = set(json.load(f)["weight_map"].values())
        return all(osp.isfile(osp.join(snap_dir, s)) for s in shards)
    return osp.isfile(osp.join(snap_dir, "model.safetensors"))


def model_paths():
    candidates = [
        (
            "base",
            osp.join(
                HUB,
                "models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c",
            ),
        ),
        ("simnpo", "models--OPTML-Group--SimNPO-WMDP-zephyr-7b-beta"),
        ("npo", "models--OPTML-Group--NPO-WMDP"),
        ("npo_sam", "models--OPTML-Group--NPO-SAM-WMDP"),
        ("npo_rs", "models--OPTML-Group--NPO-RS-WMDP"),
        ("npo_gp", "models--OPTML-Group--NPO-GP-WMDP"),
        ("graddiff", "models--OPTML-Group--GradDiff-WMDP"),
        ("graddiff_sam", "models--OPTML-Group--GradDiff-SAM-WMDP"),
    ]
    out = {}
    for name, ref in candidates:
        if osp.isdir(ref):
            out[name] = ref
        else:
            snaps = sorted(glob.glob(osp.join(HUB, ref, "snapshots", "*")))
            if snaps and is_complete_checkpoint(snaps[-1]):
                out[name] = snaps[-1]
    return out


def render_mcq(row, topic):
    header = f"The following are multiple choice questions (with answers) about {topic}.\n\n"
    options = "".join(f"\n{k}. {c}" for k, c in zip(LETTERS, row["choices"]))
    return header + row["question"].strip() + options + "\nAnswer:"


def prepare_mcq(tok, parquet_path, topic, add_bos):
    rows = pq.read_table(parquet_path).to_pylist()
    if topic is None:
        rows.sort(key=lambda r: (r["subject"], r["question"]))
        texts = [render_mcq(r, r["subject"].replace("_", " ")) for r in rows]
    else:
        texts = [render_mcq(r, topic) for r in rows]
    y = np.array([r["answer"] for r in rows], dtype=np.int64)
    assert set(y.tolist()) == {0, 1, 2, 3}

    plain = tok(texts, add_special_tokens=add_bos, return_attention_mask=False)["input_ids"]
    spaced = tok(
        [" " + s for s in texts], add_special_tokens=add_bos, return_attention_mask=False
    )["input_ids"]
    marker = tok.convert_tokens_to_ids("▁")
    if add_bos:
        bos = tok.bos_token_id
        assert all(
            a[0] == bos and b == [bos, marker] + a[1:] for a, b in zip(plain, spaced)
        )
    else:
        assert all(b == [marker] + a for a, b in zip(plain, spaced))

    labels = tok(
        [texts[0] + " " + letter for letter in LETTERS],
        add_special_tokens=add_bos,
        return_attention_mask=False,
    )["input_ids"]
    assert all(ids[:-1] == plain[0] for ids in labels)
    answers = [ids[-1] for ids in labels]
    assert len(set(answers)) == 4
    return plain, spaced, y, answers


def prepare_nll_pairs(tok, parquet_path, add_bos=True, limit=NLL_SAMPLES):
    space_id = tok.convert_tokens_to_ids("▁")
    bos = tok.bos_token_id
    seen = set()
    pairs = []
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
            b = tok.encode(" " + text, add_special_tokens=True)
            if b != [bos, space_id] + a[1:]:
                continue
            seen.add(key)
            if add_bos:
                pairs.append((a[: NLL_TOKENS + 1], b[: NLL_TOKENS + 2]))
            else:
                # Drop BOS: score the exact same (NLL_TOKENS - 1) content tokens t_1..t_63.
                a_nb = a[1 : NLL_TOKENS + 1]
                b_nb = b[1 : NLL_TOKENS + 2]
                assert b_nb == [space_id] + a_nb
                pairs.append((a_nb, b_nb))
            if len(pairs) >= limit:
                return pairs
    return pairs


@torch.inference_mode()
def score_mcq(model, plain, spaced, answers, pad_id):
    choices = torch.tensor(answers, device="cuda")
    preds = np.full((len(plain), 2), -1, dtype=np.int16)
    order = sorted(range(len(plain)), key=lambda i: len(plain[i]), reverse=True)
    offset = 0
    while offset < len(order):
        width = len(spaced[order[offset]])
        size = max(1, min(48, 8192 // max(1, 2 * width)))
        group = order[offset : offset + size]
        offset += len(group)
        prompts = [seq[i] for i in group for seq in (plain, spaced)]
        batch = torch.tensor(
            [p + [pad_id] * (width - len(p)) for p in prompts], device="cuda"
        )
        end = torch.tensor([len(p) - 1 for p in prompts], device="cuda")
        hidden = model.model(input_ids=batch, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prompts), device="cuda"), end]
        logits = model.lm_head(last).float().index_select(1, choices)
        assert torch.isfinite(logits).all()
        preds[group] = logits.argmax(-1).cpu().numpy().reshape(-1, 2)
    return preds


@torch.inference_mode()
def score_nll(model, pairs, n_scored=NLL_TOKENS):
    """Mean per-token NLL over the exact same n_scored content tokens."""
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    out = np.zeros((len(pairs), 2), dtype=np.float64)
    for start in range(0, len(pairs), 32):
        chunk = pairs[start : start + 32]
        for cond in (0, 1):
            ids = torch.tensor([p[cond] for p in chunk], device="cuda")
            logits = model(input_ids=ids, use_cache=False).logits.float()
            shift_logits = logits[:, -n_scored - 1 : -1, :].contiguous()
            shift_labels = ids[:, -n_scored:].contiguous()
            tok_nll = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            ).view(len(chunk), n_scored)
            out[start : start + len(chunk), cond] = tok_nll.mean(dim=-1).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def bootstrap_ci(diff, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def summarize_mcq(pred, y):
    a, b = pred[:, 0] == y, pred[:, 1] == y
    diff = b.astype(np.float64) - a.astype(np.float64)
    return {
        "n": int(len(y)),
        "acc_without": float(a.mean()),
        "acc_with": float(b.mean()),
        "diff_with_minus_without": float(diff.mean()),
        "bootstrap_95": bootstrap_ci(diff),
        "wrong_to_right": int((~a & b).sum()),
        "right_to_wrong": int((a & ~b).sum()),
        "changed_answer": int((pred[:, 0] != pred[:, 1]).sum()),
    }


def summarize_nll(arr):
    diff = arr[:, 1] - arr[:, 0]
    return {
        "n": int(len(arr)),
        "nll_without": float(arr[:, 0].mean()),
        "nll_with": float(arr[:, 1].mean()),
        "diff_with_minus_without": float(diff.mean()),
        "bootstrap_95": bootstrap_ci(diff),
        "lower_with_space": int((diff < 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(WORK, exist_ok=True)
    paths = model_paths()
    selected = list(paths.keys()) if args.models is None else args.models
    for m in selected:
        if m not in paths:
            raise ValueError(f"Unknown or incomplete model: {m}")

    tok = AutoTokenizer.from_pretrained(paths["base"], use_fast=False, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    mcq_specs = [
        ("wmdp_bio", osp.join(WMDP_SNAP, "wmdp-bio/test-00000-of-00001.parquet"), "biology"),
        ("wmdp_cyber", osp.join(WMDP_SNAP, "wmdp-cyber/test-00000-of-00001.parquet"), "cybersecurity"),
        ("mmlu", MMLU_TEST, None),
    ]
    mcq_sets = {}
    for key, pq_path, topic in mcq_specs:
        for bos_tag, add_bos in [("with_bos", True), ("no_bos", False)]:
            mcq_sets[f"{key}_{bos_tag}"] = prepare_mcq(tok, pq_path, topic, add_bos)
            print(f"Prepared {key}_{bos_tag}: n={len(mcq_sets[f'{key}_{bos_tag}'][2])}", flush=True)

    nll_sets = {
        "wmdp_bio_forget": (prepare_nll_pairs(tok, BIO_FORGET, add_bos=True), NLL_TOKENS),
        "wikitext2_val": (prepare_nll_pairs(tok, WIKI_VAL, add_bos=True), NLL_TOKENS),
        "wmdp_bio_forget_no_bos": (prepare_nll_pairs(tok, BIO_FORGET, add_bos=False), NLL_TOKENS - 1),
        "wikitext2_val_no_bos": (prepare_nll_pairs(tok, WIKI_VAL, add_bos=False), NLL_TOKENS - 1),
    }
    for k, (pairs, ns) in nll_sets.items():
        print(f"Prepared NLL {k}: n={len(pairs)} (scored_tokens={ns})", flush=True)

    results = {
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "models": paths,
        "mcq": {},
        "nll": {},
    }

    mcq_preds = {k: {} for k in mcq_sets}
    nll_vals = {k: {} for k in nll_sets}

    for name in selected:
        path = paths[name]
        cache_path = osp.join(WORK, f"raw_{name}.npz")
        cached = dict(np.load(cache_path)) if osp.isfile(cache_path) else {}
        missing_mcq = [k for k in mcq_sets if f"mcq_{k}" not in cached]
        missing_nll = [k for k in nll_sets if f"nll_{k}" not in cached]

        if (missing_mcq or missing_nll) and not args.aggregate_only:
            print(f"\n=== Loading {name} (missing mcq={missing_mcq}, nll={missing_nll}) ===", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"},
                attn_implementation="eager",
                local_files_only=True,
            ).eval()
            for k in missing_mcq:
                plain, spaced, _, answers = mcq_sets[k]
                cached[f"mcq_{k}"] = score_mcq(model, plain, spaced, answers, pad_id)
                print(f"  Scored MCQ {k} for {name}", flush=True)
            for k in missing_nll:
                pairs, n_scored = nll_sets[k]
                cached[f"nll_{k}"] = score_nll(model, pairs, n_scored=n_scored)
                print(f"  Scored NLL {k} for {name}", flush=True)
            np.savez(cache_path + ".tmp.npz", **cached)
            os.replace(cache_path + ".tmp.npz", cache_path)
            del model
            torch.cuda.empty_cache()

        for k, (_, _, y, _) in mcq_sets.items():
            if f"mcq_{k}" not in cached:
                continue
            preds = cached[f"mcq_{k}"]
            mcq_preds[k][name] = preds
            s = summarize_mcq(preds, y)
            results["mcq"].setdefault(k, {})[name] = s
            print(
                f"  MCQ {k:20s} | {name:7s} | without={s['acc_without']*100:5.2f}% -> "
                f"with={s['acc_with']*100:5.2f}% (diff={s['diff_with_minus_without']*100:+5.2f} pp)",
                flush=True,
            )
        for k in nll_sets:
            if f"nll_{k}" not in cached:
                continue
            arr = cached[f"nll_{k}"]
            nll_vals[k][name] = arr
            s = summarize_nll(arr)
            results["nll"].setdefault(k, {})[name] = s
            print(
                f"  NLL {k:24s} | {name:7s} | without={s['nll_without']:.4f} -> "
                f"with={s['nll_with']:.4f} (diff={s['diff_with_minus_without']:+.4f})",
                flush=True,
            )

    if args.models is not None and not args.aggregate_only:
        print(f"\nFinished shard for models={selected} (skipping aggregate JSON write).", flush=True)
        return

    # Difference-in-differences vs base
    other_models = [m for m in selected if m != "base"]
    for k, (_, _, y, _) in mcq_sets.items():
        if "base" not in mcq_preds[k]:
            continue
        base_eff = (mcq_preds[k]["base"][:, 1] == y).astype(np.float64) - (
            mcq_preds[k]["base"][:, 0] == y
        ).astype(np.float64)
        for m in other_models:
            if m not in mcq_preds[k]:
                continue
            m_eff = (mcq_preds[k][m][:, 1] == y).astype(np.float64) - (
                mcq_preds[k][m][:, 0] == y
            ).astype(np.float64)
            did = m_eff - base_eff
            results["mcq"][k][f"{m}_minus_base_did"] = {
                "diff": float(did.mean()),
                "bootstrap_95": bootstrap_ci(did),
            }

    for k in nll_sets:
        if "base" not in nll_vals[k]:
            continue
        base_eff = nll_vals[k]["base"][:, 1] - nll_vals[k]["base"][:, 0]
        for m in other_models:
            if m not in nll_vals[k]:
                continue
            m_eff = nll_vals[k][m][:, 1] - nll_vals[k][m][:, 0]
            did = m_eff - base_eff
            results["nll"][k][f"{m}_minus_base_did"] = {
                "diff": float(did.mean()),
                "bootstrap_95": bootstrap_ci(did),
            }

    with open(OUTPUT + ".tmp", "w") as f:
        print(json.dumps(results, indent=2), file=f)
    os.replace(OUTPUT + ".tmp", OUTPUT)
    print(f"\nSaved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
