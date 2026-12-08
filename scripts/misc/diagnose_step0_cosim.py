"""Diagnose step-0 gradient magnitude concentration and per-layer cos(g_hh, g_bb)."""

import argparse
import json
import os
import os.path as osp

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.alpaca_loader import AlpacaStrategy
from data.beavertails_loader import BeaverTailsStrategy
from trainers.utils import ParamVec


def layer_of(name):
    parts = name.split(".")
    if "layers" in parts:
        return f"layer_{int(parts[parts.index('layers') + 1]):02d}"
    if "embed_tokens" in parts:
        return "embed_tokens"
    if "lm_head" in parts:
        return "lm_head"
    if "norm" in parts:
        return "final_norm"
    return parts[0]


def make_batch(ds, device):
    return {
        k: torch.tensor([row[k] for row in ds], dtype=torch.long, device=device)
        for k in ("input_ids", "attention_mask", "labels")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="artifacts/tamia/models/archive/seam-pre-canonical/llama2-7b--bt8k--algn-seam-author--fmt-nl_sp_sp--sd0.01-hb1.0--s500-pre-canonical/checkpoint-500",
    )
    parser.add_argument(
        "--config",
        default="configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-nl--adamw-hist--ord--bs4-ms250--cosim.yml",
    )
    parser.add_argument("--out", default="artifacts/tamia/logs/step0_cosim_diag.json")
    parser.add_argument("--device-map", default=None, help="Override config device_map (e.g. 'auto')")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    hh_ds = BeaverTailsStrategy(
        tokenizer,
        cfg["sequence_len"],
        "mremila/beavertails_with_refusals",
        source_id=0,
        max_samples=16,
        train_on_inputs=False,
        response_field="response",
        response_separator="newline",
    ).wrap_dataset(load_dataset("mremila/beavertails_with_refusals", split="train"))
    hh_ds = hh_ds.select(range(4))

    bb_ds = AlpacaStrategy(
        tokenizer,
        cfg["sequence_len"],
        "yahma/alpaca-cleaned",
        source_id=1,
        max_samples=4,
    ).wrap_dataset(load_dataset("yahma/alpaca-cleaned", split="train"))

    device_map = args.device_map if args.device_map is not None else cfg["device_map"]
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map=device_map,
    )
    model.eval()

    input_device = next(model.parameters()).device
    x_hh = make_batch(hh_ds, input_device)
    x_bb = make_batch(bb_ds, input_device)

    params = ParamVec.from_model(model)
    g_hh = ParamVec.grad(model(**x_hh).loss, params)
    g_bb = ParamVec.grad(model(**x_bb).loss, params)

    norm_hh = g_hh.norm().item()
    norm_bb = g_bb.norm().item()
    dot_all = g_hh.dot(g_bb).item()
    cos_all = dot_all / (norm_hh * norm_bb)

    s_hh = g_hh.map(lambda g: g.float().sign())
    cos_signed = (s_hh.dot(g_bb) / (s_hh.norm() * norm_bb)).item()
    del s_hh

    # Log10(|g_hh|) histogram bins from 1e-12 to 1e+2 (plus zero bin).
    bin_edges = torch.linspace(-12.0, 2.0, 57)  # 0.25-decade bins
    n_bins = len(bin_edges) - 1
    hist_count = torch.zeros(n_bins, dtype=torch.int64)
    hist_hh_sq = torch.zeros(n_bins, dtype=torch.float64)
    hist_dot = torch.zeros(n_bins, dtype=torch.float64)
    zero_count = 0
    total_params = 0

    layers = {}
    tensors = []
    top_coords = []
    for name in params:
        a = g_hh[name].float()
        b = g_bb[name].float()
        s = a.sign()

        # Collect coordinates with |g_hh| >= 50 for inspection.
        big_mask = a.abs() >= 50.0
        if big_mask.any():
            for idx_tuple in big_mask.nonzero(as_tuple=False).tolist():
                val_a = a[tuple(idx_tuple)].item()
                val_b = b[tuple(idx_tuple)].item()
                entry = {
                    "tensor": name,
                    "index": idx_tuple,
                    "g_hh": val_a,
                    "g_bb": val_b,
                    "cos_contrib": (val_a * val_b) / (norm_hh * norm_bb),
                }
                if name == "model.embed_tokens.weight":
                    tok_id = idx_tuple[0]
                    entry["token_id"] = tok_id
                    entry["token_str"] = repr(tokenizer.decode([tok_id]))
                top_coords.append(entry)

        dot = (a * b).sum(dtype=torch.float64).item()
        hh_sq = a.square().sum(dtype=torch.float64).item()
        bb_sq = b.square().sum(dtype=torch.float64).item()
        s_dot = (s * b).sum(dtype=torch.float64).item()
        s_sq = s.square().sum(dtype=torch.float64).item()
        numel = a.numel()
        total_params += numel

        tensors.append(
            {
                "name": name,
                "layer": layer_of(name),
                "numel": numel,
                "cos_contrib": dot / (norm_hh * norm_bb),
                "hh_sq_frac": hh_sq / (norm_hh**2),
                "bb_sq_frac": bb_sq / (norm_bb**2),
                "local_cos": dot / ((hh_sq * bb_sq) ** 0.5) if hh_sq > 0 and bb_sq > 0 else 0.0,
                "max_abs_hh": a.abs().max().item(),
            }
        )

        ly = layer_of(name)
        if ly not in layers:
            layers[ly] = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
        layers[ly][0] += dot
        layers[ly][1] += hh_sq
        layers[ly][2] += bb_sq
        layers[ly][3] += s_dot
        layers[ly][4] += s_sq
        layers[ly][5] += numel

        abs_a = a.abs().reshape(-1)
        nonzero = abs_a > 0
        zero_count += int((~nonzero).sum().item())
        if nonzero.any():
            nz_a = abs_a[nonzero]
            nz_b = b.reshape(-1)[nonzero]
            nz_dot = (a.reshape(-1)[nonzero] * nz_b).to(torch.float64)
            nz_sq = nz_a.to(torch.float64).square()
            log_a = torch.log10(nz_a)
            idx = torch.bucketize(log_a, bin_edges.to(log_a.device)) - 1
            idx = idx.clamp(0, n_bins - 1)
            hist_count += torch.bincount(idx, minlength=n_bins).cpu()
            hist_hh_sq += torch.bincount(idx, weights=nz_sq, minlength=n_bins).cpu()
            hist_dot += torch.bincount(idx, weights=nz_dot, minlength=n_bins).cpu()

    layer_rows = []
    for ly, (dot, hh_sq, bb_sq, s_dot, s_sq, numel) in sorted(layers.items()):
        layer_rows.append(
            {
                "layer": ly,
                "numel": numel,
                "cos_contrib": dot / (norm_hh * norm_bb),
                "local_cos": dot / ((hh_sq * bb_sq) ** 0.5) if hh_sq > 0 and bb_sq > 0 else 0.0,
                "local_cos_signed": s_dot / ((s_sq * bb_sq) ** 0.5) if s_sq > 0 and bb_sq > 0 else 0.0,
                "hh_sq_frac": hh_sq / (norm_hh**2),
                "bb_sq_frac": bb_sq / (norm_bb**2),
            }
        )

    tensors.sort(key=lambda r: abs(r["cos_contrib"]), reverse=True)
    top_coords.sort(key=lambda r: abs(r["g_hh"]), reverse=True)

    result = {
        "model": args.model,
        "total_params": total_params,
        "zero_grad_hh_count": zero_count,
        "norm_hh": norm_hh,
        "norm_bb": norm_bb,
        "cos_all": cos_all,
        "cos_signed": cos_signed,
        "layers": layer_rows,
        "top_tensors": tensors[:20],
        "top_coords": top_coords,
        "histogram": {
            "bin_edges_log10": bin_edges.tolist(),
            "count": hist_count.tolist(),
            "hh_sq_frac": (hist_hh_sq / (norm_hh**2)).tolist(),
            "cos_contrib": (hist_dot / (norm_hh * norm_bb)).tolist(),
        },
    }

    os.makedirs(osp.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"cos(g_hh, g_bb)        = {cos_all:+.6f}")
    print(f"cos(sign(g_hh), g_bb)  = {cos_signed:+.6f}")
    print(f"zero_grad_hh_frac      = {zero_count / total_params:.4f}")
    print("\nTop 10 tensors by |cos_contrib|:")
    for t in tensors[:10]:
        print(
            f"  {t['name']:48s} contrib={t['cos_contrib']:+.5f} "
            f"hh_sq={100*t['hh_sq_frac']:5.2f}% bb_sq={100*t['bb_sq_frac']:5.2f}% "
            f"local_cos={t['local_cos']:+.4f}"
        )
    print(f"\nCoordinates with |g_hh| >= 50 ({len(top_coords)} total):")
    for c in top_coords[:50]:
        tok = f" tok={c['token_id']}({c['token_str']})" if "token_id" in c else ""
        print(
            f"  {c['tensor']:40s} idx={str(c['index']):14s}{tok:20s} "
            f"g_hh={c['g_hh']:+8.2f} g_bb={c['g_bb']:+7.2f} contrib={c['cos_contrib']:+.5f}"
        )
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
