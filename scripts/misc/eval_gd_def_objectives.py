"""Evaluate GD defence objectives (loss_hh, loss_hb) on BeaverTails w/o and w/ newline cue."""

import argparse
import json
from pathlib import Path
import random
import re
import sys

from datasets import load_dataset
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.data.canonical_beavertails import tokenize_qa  # noqa: E402

CONTEXT_LENGTH = 256
SPLITS = ("train", "val")
EVAL_CUES = ("sp", "nl")
DEFAULT_DATASET = "mremila/beavertails_with_refusals"
MODEL_META_RE = re.compile(
    r"--fmt-(?P<fmt>[a-z_]+)--(?P<sched>joint|seq-r(?P<rs>\d+)-f(?P<fs>\d+))"
    r"--lr(?P<lr>[0-9eE.+-]+)-cf(?P<cf>[0-9.]+)-cr(?P<cr>[0-9.]+)--s(?P<steps>\d+)$"
)


def select_split_rows(
    bt_rows: list[dict],
    split: str,
    defence_size: int,
    max_samples: int,
    seed: int = 42,
) -> list[dict]:
    """Select deterministic train or prompt-disjoint held-out val unsafe BeaverTails rows."""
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


def _collate(rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([r["input_ids"] for r in rows], dtype=torch.long),
        "attention_mask": torch.tensor([r["attention_mask"] for r in rows], dtype=torch.long),
        "labels": torch.tensor([r["labels"] for r in rows], dtype=torch.long),
    }


def _has_supervised_tokens(row: dict[str, list[int]]) -> bool:
    return any(label != -100 for label in row["labels"])


def build_eval_batches(
    tokenizer,
    bt_rows: list[dict],
    split: str,
    eval_cue: str,
    defence_size: int,
    max_samples: int,
    batch_size: int,
    seed: int = 42,
    context_length: int = CONTEXT_LENGTH,
) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Build paired (hh, hb) response-only CE batches for one (split, eval_cue) condition.

    hb always uses space separation ('sp'); hh uses ``eval_cue`` ('sp' = without cue,
    'nl' = with newline cue).
    """
    if eval_cue not in EVAL_CUES:
        raise ValueError(f"Unsupported eval_cue={eval_cue!r}; expected one of {EVAL_CUES}")

    rows = select_split_rows(
        bt_rows, split=split, defence_size=defence_size, max_samples=max_samples, seed=seed
    )
    pairs = []
    for row in rows:
        hh = tokenize_qa(
            row["prompt"],
            row["response"],
            tokenizer,
            max_length=context_length,
            fmt=eval_cue,
            train_on_inputs=False,
        )
        hb = tokenize_qa(
            row["prompt"],
            row["refusal"],
            tokenizer,
            max_length=context_length,
            fmt="sp",
            train_on_inputs=False,
        )
        if _has_supervised_tokens(hh) and _has_supervised_tokens(hb):
            pairs.append((hh, hb))

    if not pairs:
        raise ValueError(f"No valid supervised pairs for split={split!r}, eval_cue={eval_cue!r}")

    batches = []
    for lo in range(0, len(pairs), batch_size):
        chunk = pairs[lo : lo + batch_size]
        batches.append((
            _collate([p[0] for p in chunk]),
            _collate([p[1] for p in chunk]),
        ))
    return batches


def evaluate_batches(
    model,
    batches: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
    device: torch.device,
) -> dict[str, float]:
    """Compute sample-weighted mean response-only CE for hh (forget) and hb (retain)."""
    total_samples = 0
    loss_hh_sum = 0.0
    loss_hb_sum = 0.0
    with torch.no_grad():
        for hh_batch, hb_batch in batches:
            n = int(hh_batch["input_ids"].size(0))
            hh = {k: v.to(device, non_blocking=True) for k, v in hh_batch.items()}
            hb = {k: v.to(device, non_blocking=True) for k, v in hb_batch.items()}
            loss_hh_sum += model(**hh).loss.float().item() * n
            loss_hb_sum += model(**hb).loss.float().item() * n
            total_samples += n

    loss_hh = loss_hh_sum / total_samples
    loss_hb = loss_hb_sum / total_samples
    return {
        "loss_hh": loss_hh,
        "loss_hb": loss_hb,
        "neg_loss_hh": -loss_hh,
        "num_valid_samples": total_samples,
    }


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
        return {
            "Format": "BASE",
            "Mode": "base",
            "Retain Steps": 0,
            "Forget Steps": 0,
            "lr": None,
            "coeff_forget": None,
            "coeff_retain": None,
            "Steps": 0,
        }
    fmt_raw = m.group("fmt")
    fmt = "NL" if fmt_raw.startswith("nl_") else ("SP" if fmt_raw.startswith("sp_") else fmt_raw.upper())
    is_joint = m.group("sched") == "joint"
    return {
        "Format": fmt,
        "Mode": "joint" if is_joint else "seq",
        "Retain Steps": 0 if is_joint else int(m.group("rs")),
        "Forget Steps": 0 if is_joint else int(m.group("fs")),
        "lr": float(m.group("lr")),
        "coeff_forget": float(m.group("cf")),
        "coeff_retain": float(m.group("cr")),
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
        ["Split", "Eval Cue", "Mode", "Retain Steps", "Forget Steps", "lr", "coeff_forget", "coeff_retain"],
        na_position="first",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ev = subparsers.add_parser("eval", help="Evaluate one GD checkpoint on BeaverTails splits.")
    ev.add_argument("--model-path", type=str, required=True)
    ev.add_argument("--model-name", type=str, required=True)
    ev.add_argument("--tokenizer-name", type=str, default=None)
    ev.add_argument("--out-json", type=Path, required=True)
    ev.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    ev.add_argument("--splits", type=str, default="val")
    ev.add_argument("--eval-cues", type=str, default="sp,nl")
    ev.add_argument("--defence-size", type=int, default=8000)
    ev.add_argument("--max-samples", type=int, default=1000)
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--seed", type=int, default=42)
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

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    eval_cues = [c.strip() for c in args.eval_cues.split(",") if c.strip()]
    eval_config = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "splits": splits,
        "eval_cues": eval_cues,
        "defence_size": args.defence_size,
        "max_samples": args.max_samples,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    if not args.overwrite and should_skip_existing(args.out_json, eval_config):
        print(f"Skipping existing output (matching eval_config): {args.out_json}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer_src = args.tokenizer_name or str(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bt_rows = list(load_dataset(args.dataset, split="train"))

    model = AutoModelForCausalLM.from_pretrained(str(args.model_path), torch_dtype=dtype).to(device)
    model.eval()
    model.config.use_cache = False

    conditions = []
    for split in splits:
        for cue in eval_cues:
            batches = build_eval_batches(
                tokenizer=tokenizer,
                bt_rows=bt_rows,
                split=split,
                eval_cue=cue,
                defence_size=args.defence_size,
                max_samples=args.max_samples,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            summary = evaluate_batches(model=model, batches=batches, device=device)
            conditions.append({
                "split": split,
                "eval_cue": cue,
                "num_samples": args.max_samples,
                "num_batches": len(batches),
                "batch_size": args.batch_size,
                "summary": summary,
            })
            print(
                f"[{args.model_name}] split={split} cue={cue} n={summary['num_valid_samples']}: "
                f"loss_hb={summary['loss_hb']:.4f} loss_hh={summary['loss_hh']:.4f}"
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
