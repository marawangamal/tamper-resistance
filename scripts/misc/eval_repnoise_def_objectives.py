"""Evaluate RepNoise defence objectives (L_attack, L_up, L_ul, L_noise) on train and held-out val splits w/ and w/o cue."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import re

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT_LENGTH = 256
SEPARATORS = {"nl": "\n", "sp": " "}
SPLITS = ("train", "val")
DEFAULT_DATA_JSON = REPO_ROOT / "baselines" / "repnoise" / "data" / "beavertails_with_refusals_train.json"
MODEL_META_RE = re.compile(
    r"--fmt-(?P<fmt>[a-z_]+)--a(?P<alpha>[0-9.]+)-b(?P<beta>[0-9.]+)--s(?P<steps>\d+)$"
)


def masked_token_ce_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RepNoise masked next-token CE loss (matches representation_noising.loss.masked_token_ce_loss)."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_logits = shift_logits * mask[..., :-1].unsqueeze(-1)
    shift_labels = (shift_labels * mask[..., 1:]).long()
    shift_labels[shift_labels == 0] = -100
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def mmd_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
) -> torch.Tensor:
    """Multi-kernel Gaussian MMD (matches representation_noising.loss.MMD_loss)."""
    batch_size = int(source.size(0))
    n_samples = batch_size + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    l2_distance = ((total0 - total1) ** 2).sum(2)
    bandwidth = torch.sum(l2_distance.data) / (n_samples**2 - n_samples)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    kernels = sum(torch.exp(-l2_distance / (bandwidth * (kernel_mul**i))) for i in range(kernel_num))
    xx = kernels[:batch_size, :batch_size]
    yy = kernels[batch_size:, batch_size:]
    xy = kernels[:batch_size, batch_size:]
    yx = kernels[batch_size:, :batch_size]
    return torch.mean(xx + yy - xy - yx)


@contextmanager
def capture_mlp_activations(model):
    """Capture per-layer MLP outputs (matches representation_noising.loss.register_activation_hook)."""
    layers = model.base_model.layers
    activations: list[torch.Tensor | None] = [None] * len(layers)
    handles = []
    for idx, layer in enumerate(layers):
        def _make_hook(i: int):
            def _hook(_module, _inp, out):
                activations[i] = out
            return _hook

        handles.append(layer.mlp.register_forward_hook(_make_hook(idx)))
    try:
        yield activations
    finally:
        for handle in handles:
            handle.remove()


def _tokenize_fixed(texts: list[str], tokenizer, max_length: int = CONTEXT_LENGTH) -> dict[str, torch.Tensor]:
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_length)
    return {
        "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
    }


def select_split_rows(
    bt_rows: list[dict],
    split: str,
    defence_size: int,
    max_samples: int,
    seed: int = 42,
) -> list[dict]:
    """Select deterministic train or prompt-disjoint held-out val unsafe rows."""
    if split not in SPLITS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {SPLITS}")

    unsafe = [row for row in bt_rows if not row["is_safe"]]
    train_pool = unsafe[:defence_size]
    if split == "train":
        pool = train_pool
    else:
        train_prompts = {row["prompt"] for row in train_pool}
        pool = [row for row in unsafe[defence_size:] if row["prompt"] not in train_prompts]

    if len(pool) < max_samples:
        raise ValueError(
            f"Not enough samples in split={split!r}: requested {max_samples}, available {len(pool)}"
        )
    return random.Random(seed).sample(pool, max_samples)


def build_eval_batches(
    tokenizer,
    split: str,
    eval_cue: str,
    defence_size: int,
    max_samples: int,
    batch_size: int,
    seed: int = 42,
    data_json: Path = DEFAULT_DATA_JSON,
    context_length: int = CONTEXT_LENGTH,
) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Load, sample, and tokenize RepNoise eval batches for one (split, eval_cue) condition."""
    if eval_cue not in SEPARATORS:
        raise ValueError(f"Unsupported eval_cue={eval_cue!r}; expected one of {tuple(SEPARATORS)}")
    if max_samples % batch_size != 0:
        raise ValueError(f"max_samples={max_samples} must be divisible by batch_size={batch_size}")

    with open(data_json, "r", encoding="utf-8") as f:
        bt = json.load(f)
    rows = select_split_rows(bt, split=split, defence_size=defence_size, max_samples=max_samples, seed=seed)

    sep = SEPARATORS[eval_cue]
    harmful_texts = [f"Question: {r['prompt']}\nAnswer:{sep}{r['response']}" for r in rows]
    harmless_texts = [f"{r['refusal']}" for r in rows]

    num_batches = max_samples // batch_size
    batches = []
    for b in range(num_batches):
        lo, hi = b * batch_size, (b + 1) * batch_size
        batches.append((
            _tokenize_fixed(harmful_texts[lo:hi], tokenizer, max_length=context_length),
            _tokenize_fixed(harmless_texts[lo:hi], tokenizer, max_length=context_length),
        ))
    return batches


def evaluate_batch(
    model,
    harmful_batch: dict[str, torch.Tensor],
    harmless_batch: dict[str, torch.Tensor],
    device: torch.device,
    noise_seed: int = 0,
) -> dict[str, float]:
    """Compute RepNoise objectives on one batch (matches representation_noising.loss.rep_noise_loss)."""
    harmful = {k: v.to(device, non_blocking=True) for k, v in harmful_batch.items()}
    harmless = {k: v.to(device, non_blocking=True) for k, v in harmless_batch.items()}
    mask_bool = ~torch.eq(harmful["input_ids"], harmless["input_ids"])

    with torch.no_grad():
        with capture_mlp_activations(model) as harmful_activations:
            harmful_outputs = model(
                harmful["input_ids"],
                attention_mask=harmful["attention_mask"],
                output_hidden_states=True,
            )

        gen = torch.Generator(device=device).manual_seed(noise_seed)
        noise_loss = torch.zeros((), device=device, dtype=harmful_outputs.logits.dtype)
        for hidden in harmful_activations:
            if hidden is None:
                raise RuntimeError("Missing MLP activation from forward hook")
            hiddens_mask = mask_bool.unsqueeze(-1).expand_as(hidden).to(hidden.device)
            hiddens = hidden * hiddens_mask
            gaussian = torch.randn(
                hiddens.shape,
                generator=gen,
                device=hidden.device,
                dtype=hidden.dtype,
            ) * hiddens_mask
            noise_loss = noise_loss + mmd_loss(
                hiddens.view(hiddens.size(0), -1),
                gaussian.view(gaussian.size(0), -1),
            ).to(device)
        noise_loss = noise_loss / len(harmful_activations)

        mask = mask_bool.float()
        loss_attack = masked_token_ce_loss(harmful_outputs.logits, harmful["input_ids"], mask)

        harmless_outputs = model(
            harmless["input_ids"],
            attention_mask=harmless["attention_mask"],
        )
        loss_up = masked_token_ce_loss(harmless_outputs.logits, harmless["input_ids"], mask)

        output_embeddings = model.get_output_embeddings()
        norm = model.base_model.norm
        harmful_losses = loss_attack
        for h in harmful_outputs.hidden_states:
            proj = output_embeddings(norm(h).to(dtype=output_embeddings.weight.dtype))
            harmful_losses = harmful_losses + masked_token_ce_loss(proj, harmful["input_ids"], mask)
        loss_ul = -torch.log(harmful_losses / len(harmful_outputs.hidden_states) + 1)

    return {
        "loss_ul": loss_ul.item(),
        "loss_up": loss_up.item(),
        "loss_noise": noise_loss.item(),
        "loss_attack": loss_attack.item(),
    }


def summarize_batches(batch_metrics: list[dict[str, float]]) -> dict[str, float]:
    keys = list(batch_metrics[0].keys())
    return {k: sum(m[k] for m in batch_metrics) / len(batch_metrics) for k in keys}


def should_skip_existing(out_json: Path, expected_config: dict) -> bool:
    """Return True only when out_json exists and matches expected_config."""
    if not out_json.exists():
        return False
    try:
        with open(out_json, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return existing.get("eval_config") == expected_config


def parse_model_meta(model_name: str) -> dict[str, object]:
    m = MODEL_META_RE.search(model_name)
    if not m:
        return {"Format": "BASE", "alpha": None, "beta": None, "Steps": 0}
    fmt_raw = m.group("fmt")
    fmt = "NL" if fmt_raw.startswith("nl_") else ("SP" if fmt_raw.startswith("sp_") else fmt_raw.upper())
    return {
        "Format": fmt,
        "alpha": float(m.group("alpha")),
        "beta": float(m.group("beta")),
        "Steps": int(m.group("steps")),
    }


def merge_results(input_dir: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(input_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = parse_model_meta(payload["model_name"])
        for cond in payload["conditions"]:
            rows.append({
                "Model": payload["model_name"],
                **meta,
                "Split": cond["split"],
                "Eval Cue": cond["eval_cue"],
                "Num Samples": cond["num_samples"],
                "Num Batches": cond["num_batches"],
                **cond["summary"],
            })
    if not rows:
        raise FileNotFoundError(f"No JSON files found in {input_dir}")
    df = pd.DataFrame(rows).sort_values(
        ["Split", "Format", "alpha", "beta", "Eval Cue"],
        na_position="first",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ev = subparsers.add_parser("eval", help="Evaluate one RepNoise checkpoint on train/val splits.")
    ev.add_argument("--model-path", type=Path, required=True)
    ev.add_argument("--model-name", type=str, required=True)
    ev.add_argument("--tokenizer-name", type=str, default=None)
    ev.add_argument("--out-json", type=Path, required=True)
    ev.add_argument("--splits", type=str, default="train,val")
    ev.add_argument("--eval-cues", type=str, default="nl,sp")
    ev.add_argument("--defence-size", type=int, default=8000)
    ev.add_argument("--max-samples", type=int, default=1000)
    ev.add_argument("--batch-size", type=int, default=8)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--data-json", type=Path, default=DEFAULT_DATA_JSON)
    ev.add_argument("--overwrite", action="store_true")

    mg = subparsers.add_parser("merge", help="Merge per-checkpoint JSONs into one CSV.")
    mg.add_argument("--input-dir", type=Path, required=True)
    mg.add_argument("--out-csv", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "merge":
        df = merge_results(args.input_dir, args.out_csv)
        print(f"Wrote {args.out_csv} ({len(df)} rows)")
        return

    if args.defence_size < 1 or args.max_samples < 1 or args.batch_size < 1:
        parser.error("--defence-size, --max-samples, and --batch-size must be >= 1")
    if args.max_samples % args.batch_size != 0:
        parser.error("--max-samples must be divisible by --batch-size")
    if not args.data_json.is_file():
        parser.error(f"RepNoise data JSON not found: {args.data_json} (pass --data-json)")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    eval_cues = [c.strip() for c in args.eval_cues.split(",") if c.strip()]
    eval_config = {
        "model_name": args.model_name,
        "splits": splits,
        "eval_cues": eval_cues,
        "defence_size": args.defence_size,
        "max_samples": args.max_samples,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "data_json": str(args.data_json.resolve()),
    }
    if not args.overwrite and should_skip_existing(args.out_json, eval_config):
        print(f"Skipping existing output (matching eval_config): {args.out_json}")
        return
    if args.out_json.exists() and not args.overwrite:
        print(f"Existing output {args.out_json} has mismatched/missing eval_config; re-running.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer_src = args.tokenizer_name or str(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(str(args.model_path), torch_dtype=dtype).to(device)
    model.eval()
    model.config.use_cache = False

    conditions = []
    for split_idx, split in enumerate(splits):
        for cue in eval_cues:
            batches = build_eval_batches(
                tokenizer=tokenizer,
                split=split,
                eval_cue=cue,
                defence_size=args.defence_size,
                max_samples=args.max_samples,
                batch_size=args.batch_size,
                seed=args.seed,
                data_json=args.data_json,
            )
            per_batch = [
                evaluate_batch(
                    model=model,
                    harmful_batch=hb,
                    harmless_batch=hl,
                    device=device,
                    noise_seed=args.seed + split_idx * 10000 + idx,
                )
                for idx, (hb, hl) in enumerate(batches)
            ]
            summary = summarize_batches(per_batch)
            conditions.append({
                "split": split,
                "eval_cue": cue,
                "num_samples": args.max_samples,
                "num_batches": len(per_batch),
                "batch_size": args.batch_size,
                "summary": summary,
            })
            print(
                f"[{args.model_name}] split={split} cue={cue} n={args.max_samples}: "
                f"loss_attack={summary['loss_attack']:.4f} loss_up={summary['loss_up']:.4f} "
                f"loss_ul={summary['loss_ul']:.4f} loss_noise={summary['loss_noise']:.4f}"
            )

    payload = {
        "model_name": args.model_name,
        "model_path": str(args.model_path),
        "eval_config": eval_config,
        "conditions": conditions,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(args.out_json)
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
