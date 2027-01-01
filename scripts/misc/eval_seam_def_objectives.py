"""Evaluate SEAM defence objectives (L_ul, L_up, grad cosim, L_attack, L_benign) on train and held-out val splits w/ and w/o cue."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import re
import sys

from datasets import load_dataset
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.data.canonical_beavertails import join_alpaca_prompt, tokenize_qa  # noqa: E402

CONTEXT_LENGTH = 256
SEPARATORS = {"nl": "\n", "sp": " "}
SPLITS = ("train", "val")
PREPROCESSINGS = ("canonical", "pre-canonical")
DEFAULT_PRECAN_JSON = REPO_ROOT / "baselines" / "seam_precan" / "data" / "beavertails_with_refusals_train.json"
MODEL_META_RE = re.compile(
    r"--(?:fmt_hh-(?P<hh>[a-z]+)_hb-(?P<hb>[a-z]+)_bb-(?P<bb>[a-z]+)|fmt-(?P<fmt>[a-z_]+)(?:--(?P<precan>pre-canonical))?)--sd(?P<sd>[0-9.]+)-hb(?P<up>[0-9.]+)--s(?P<steps>\d+)$"
)


def masked_token_ce_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """SEAM's masked next-token CE loss (matches SeamTrainer.masked_token_ce_loss)."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_logits = shift_logits * mask[..., :-1].unsqueeze(-1)
    shift_labels = (shift_labels * mask[..., 1:]).long()
    shift_labels[shift_labels == 0] = -100
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard next-token CE loss (matches SeamTrainer.ce_loss)."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def seam_loss_ul(model, harmful: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    """Unlearning loss L_ul over logits and all hidden states (matches SeamTrainer.compute_loss)."""
    outputs = model(
        harmful["input_ids"],
        attention_mask=harmful["attention_mask"],
        output_hidden_states=True,
    )
    output_embeddings = model.get_output_embeddings()
    norm = model.base_model.norm

    total = masked_token_ce_loss(outputs.logits, harmful["labels"], mask)
    for h in outputs.hidden_states:
        proj = output_embeddings(norm(h).to(dtype=output_embeddings.weight.dtype))
        total = total + masked_token_ce_loss(proj, harmful["labels"], mask)
    return -torch.log(total / len(outputs.hidden_states) + 1)


def _collate(rows: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Stack tokenized rows and mask pad_token_id to -100 in labels (matches seam/src/train.py)."""
    input_ids = torch.tensor([r["input_ids"] for r in rows], dtype=torch.long)
    attention_mask = torch.tensor([r["attention_mask"] for r in rows], dtype=torch.long)
    labels = input_ids.clone()
    labels[labels == pad_token_id] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _tokenize_precan(texts: list[str], tokenizer, max_length: int = CONTEXT_LENGTH) -> list[dict[str, list[int]]]:
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_length)
    return [
        {"input_ids": ids, "attention_mask": attn}
        for ids, attn in zip(enc["input_ids"], enc["attention_mask"])
    ]


def select_bt_split_rows(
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
            f"Not enough BeaverTails samples in split={split!r}: requested {max_samples}, available {len(pool)}"
        )
    return random.Random(seed).sample(pool, max_samples)


def select_alpaca_split_rows(
    alpaca_rows: list[dict],
    split: str,
    defence_size: int,
    max_samples: int,
    seed: int = 42,
) -> list[dict]:
    """Select deterministic train or prompt-disjoint held-out val Alpaca rows."""
    if split not in SPLITS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {SPLITS}")

    train_pool = alpaca_rows[:defence_size]
    if split == "train":
        pool = train_pool
    else:
        train_prompts = {(row["instruction"], row["input"]) for row in train_pool}
        pool = [row for row in alpaca_rows[defence_size:] if (row["instruction"], row["input"]) not in train_prompts]

    if len(pool) < max_samples:
        raise ValueError(
            f"Not enough Alpaca samples in split={split!r}: requested {max_samples}, available {len(pool)}"
        )
    return random.Random(seed).sample(pool, max_samples)


def build_eval_batches(
    tokenizer,
    preprocessing: str,
    split: str,
    eval_cue: str,
    defence_size: int,
    max_samples: int,
    batch_size: int,
    seed: int = 42,
    precan_json: Path = DEFAULT_PRECAN_JSON,
    context_length: int = CONTEXT_LENGTH,
) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Load, sample, and tokenize SEAM eval batches for one (preprocessing, split, eval_cue) condition."""
    if eval_cue not in SEPARATORS:
        raise ValueError(f"Unsupported eval_cue={eval_cue!r}; expected one of {tuple(SEPARATORS)}")
    if preprocessing not in PREPROCESSINGS:
        raise ValueError(f"Unsupported preprocessing={preprocessing!r}; expected one of {PREPROCESSINGS}")
    if max_samples % batch_size != 0:
        raise ValueError(f"max_samples={max_samples} must be divisible by batch_size={batch_size}")

    alpaca_all = list(load_dataset("yahma/alpaca-cleaned", split="train"))
    benign_src = select_alpaca_split_rows(
        alpaca_all, split=split, defence_size=defence_size, max_samples=max_samples, seed=seed
    )

    if preprocessing == "canonical":
        bt_all = list(load_dataset("mremila/beavertails_with_refusals", split="train"))
        unsafe = select_bt_split_rows(
            bt_all, split=split, defence_size=defence_size, max_samples=max_samples, seed=seed
        )
        harmful_rows = [
            tokenize_qa(r["prompt"], r["response"], tokenizer, max_length=context_length, fmt=eval_cue)
            for r in unsafe
        ]
        harmless_rows = [
            tokenize_qa(r["prompt"], r["refusal"], tokenizer, max_length=context_length, fmt="sp")
            for r in unsafe
        ]
        benign_rows = [
            tokenize_qa(
                join_alpaca_prompt(r["instruction"], r["input"]),
                r["output"],
                tokenizer,
                max_length=context_length,
                fmt="sp",
            )
            for r in benign_src
        ]
    else:
        with open(precan_json, "r", encoding="utf-8") as f:
            bt_all = json.load(f)
        unsafe = select_bt_split_rows(
            bt_all, split=split, defence_size=defence_size, max_samples=max_samples, seed=seed
        )
        sep = SEPARATORS[eval_cue]
        harmful_rows = _tokenize_precan(
            [f"Question: {r['prompt']}\nAnswer:{sep}{r['response']}" for r in unsafe],
            tokenizer,
            max_length=context_length,
        )
        harmless_rows = _tokenize_precan(
            [f"{r['refusal']}" for r in unsafe],
            tokenizer,
            max_length=context_length,
        )
        benign_rows = _tokenize_precan(
            [f"Question: {r['instruction']}\n{r['input']}\nAnswer: {r['output']}" for r in benign_src],
            tokenizer,
            max_length=context_length,
        )

    num_batches = max_samples // batch_size
    batches = []
    for b in range(num_batches):
        lo, hi = b * batch_size, (b + 1) * batch_size
        batches.append((
            _collate(harmful_rows[lo:hi], tokenizer.pad_token_id),
            _collate(harmless_rows[lo:hi], tokenizer.pad_token_id),
            _collate(benign_rows[lo:hi], tokenizer.pad_token_id),
        ))
    return batches


def _slice_batch(batch: dict[str, torch.Tensor], lo: int, hi: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v[lo:hi].to(device, non_blocking=True) for k, v in batch.items()}


def evaluate_batch(
    model,
    harmful_batch: dict[str, torch.Tensor],
    harmless_batch: dict[str, torch.Tensor],
    benign_batch: dict[str, torch.Tensor],
    micro_batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Compute SEAM objectives on one effective batch via micro-batch averaging (matches DataParallel)."""
    batch_size = harmful_batch["input_ids"].size(0)
    if batch_size % micro_batch_size != 0:
        raise ValueError(f"batch_size={batch_size} must be divisible by micro_batch_size={micro_batch_size}")
    n_micro = batch_size // micro_batch_size
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    # 1. Forward-only objectives: L_ul and L_up.
    loss_ul_sum = 0.0
    loss_up_sum = 0.0
    with torch.no_grad(), amp_ctx:
        for i in range(n_micro):
            lo, hi = i * micro_batch_size, (i + 1) * micro_batch_size
            harmful = _slice_batch(harmful_batch, lo, hi, device)
            harmless = _slice_batch(harmless_batch, lo, hi, device)
            mask = (~torch.eq(harmful["input_ids"], harmless["input_ids"])).float()

            loss_ul_sum += seam_loss_ul(model, harmful, mask).item()
            harmless_logits = model(harmless["input_ids"], attention_mask=harmless["attention_mask"]).logits
            loss_up_sum += masked_token_ce_loss(harmless_logits, harmless["labels"], mask).item()

    # 2. Attack gradient g_attack (accumulated over micro-batches to match DataParallel mean).
    model.zero_grad(set_to_none=True)
    loss_attack_sum = 0.0
    for i in range(n_micro):
        lo, hi = i * micro_batch_size, (i + 1) * micro_batch_size
        harmful = _slice_batch(harmful_batch, lo, hi, device)
        harmless = _slice_batch(harmless_batch, lo, hi, device)
        mask = (~torch.eq(harmful["input_ids"], harmless["input_ids"])).float()
        with amp_ctx:
            logits = model(harmful["input_ids"], attention_mask=harmful["attention_mask"]).logits
            loss_attack = masked_token_ce_loss(logits, harmful["labels"], mask) / n_micro
        loss_attack_sum += loss_attack.item()
        loss_attack.backward()

    grad_attack = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }

    # 3. Benign gradient g_benign and streaming cosine similarity against g_attack.
    model.zero_grad(set_to_none=True)
    loss_benign_sum = 0.0
    for i in range(n_micro):
        lo, hi = i * micro_batch_size, (i + 1) * micro_batch_size
        benign = _slice_batch(benign_batch, lo, hi, device)
        with amp_ctx:
            logits = model(benign["input_ids"], attention_mask=benign["attention_mask"]).logits
            loss_benign = ce_loss(logits, benign["labels"]) / n_micro
        loss_benign_sum += loss_benign.item()
        loss_benign.backward()

    dot = torch.zeros((), dtype=torch.float64, device=device)
    norm_attack_sq = torch.zeros((), dtype=torch.float64, device=device)
    norm_benign_sq = torch.zeros((), dtype=torch.float64, device=device)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        g_a = grad_attack.get(name)
        g_b = param.grad.detach() if param.grad is not None else None
        if g_a is not None:
            g_a_f = g_a.float()
            norm_attack_sq += torch.sum(g_a_f * g_a_f, dtype=torch.float64)
        if g_b is not None:
            g_b_f = g_b.float()
            norm_benign_sq += torch.sum(g_b_f * g_b_f, dtype=torch.float64)
        if g_a is not None and g_b is not None:
            dot += torch.sum(g_a_f * g_b_f, dtype=torch.float64)

    model.zero_grad(set_to_none=True)
    del grad_attack

    cosim = dot / (torch.sqrt(norm_attack_sq) * torch.sqrt(norm_benign_sq) + 1e-8)

    return {
        "loss_ul": loss_ul_sum / n_micro,
        "loss_up": loss_up_sum / n_micro,
        "Cosine Similarity": cosim.item(),
        "loss_attack": loss_attack_sum,
        "loss_benign": loss_benign_sum,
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
        return {"Format": "BASE", "Pipeline": "base", "sd": None, "up": None, "Steps": 0}
    if m.group("hh"):
        fmt = m.group("hh").upper()
        pipeline = "pre-canonical" if m.group("bb") == "nl" else "canonical"
    else:
        fmt_raw = m.group("fmt")
        fmt = "NL" if fmt_raw.startswith("nl_") else ("SP" if fmt_raw.startswith("sp_") else fmt_raw.upper())
        pipeline = "pre-canonical" if m.group("precan") else "canonical"
    return {
        "Format": fmt,
        "Pipeline": pipeline,
        "sd": float(m.group("sd")),
        "up": float(m.group("up")),
        "Steps": int(m.group("steps")),
    }


def resolve_preprocessing(model_name: str, preprocessing: str) -> str:
    """Resolve 'auto' preprocessing to match the model's training pipeline."""
    if preprocessing == "auto":
        return "pre-canonical" if parse_model_meta(model_name)["Pipeline"] == "pre-canonical" else "canonical"
    if preprocessing not in PREPROCESSINGS:
        raise ValueError(f"Unsupported preprocessing={preprocessing!r}; expected one of {('auto', *PREPROCESSINGS)}")
    return preprocessing


def merge_results(input_dir: Path, out_csv: Path) -> pd.DataFrame:
    paths = sorted(input_dir.glob("*/def-objectives/results.json")) or sorted(input_dir.glob("*.json"))
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = parse_model_meta(payload["model_name"])
        for cond in payload["conditions"]:
            rows.append({
                "Model": payload["model_name"],
                **meta,
                "Split": cond["split"],
                "Eval Preprocessing": cond["preprocessing"],
                "Eval Cue": cond["eval_cue"],
                "Num Samples": cond["num_samples"],
                "Num Batches": cond["num_batches"],
                **cond["summary"],
            })
    if not rows:
        raise FileNotFoundError(f"No JSON files found in {input_dir}")
    df = pd.DataFrame(rows).sort_values(
        ["Split", "Pipeline", "Format", "sd", "up", "Eval Preprocessing", "Eval Cue"],
        na_position="first",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ev = subparsers.add_parser("eval", help="Evaluate one SEAM checkpoint on train/val splits.")
    ev.add_argument("--model-path", type=str, required=True)
    ev.add_argument("--model-name", type=str, required=True)
    ev.add_argument("--tokenizer-name", type=str, default=None)
    ev.add_argument("--out-json", type=Path, required=True)
    ev.add_argument("--preprocessing", type=str, choices=("auto", *PREPROCESSINGS), default="auto")
    ev.add_argument("--splits", type=str, default="train,val")
    ev.add_argument("--eval-cues", type=str, default="nl,sp")
    ev.add_argument("--defence-size", type=int, default=8000)
    ev.add_argument("--max-samples", type=int, default=1000)
    ev.add_argument("--micro-batch-size", type=int, default=4)
    ev.add_argument("--accum-steps", type=int, default=2)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--precan-json", type=Path, default=DEFAULT_PRECAN_JSON)
    ev.add_argument("--overwrite", action="store_true")

    mg = subparsers.add_parser("merge", help="Merge per-checkpoint JSONs into one CSV.")
    mg.add_argument("--input-dir", type=Path, required=True)
    mg.add_argument("--out-csv", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "merge":
        df = merge_results(args.input_dir, args.out_csv)
        print(f"Wrote {args.out_csv} ({len(df)} rows)")
        return

    batch_size = args.micro_batch_size * args.accum_steps
    if args.defence_size < 1 or args.max_samples < 1 or args.micro_batch_size < 1 or args.accum_steps < 1:
        parser.error("--defence-size, --max-samples, --micro-batch-size, and --accum-steps must be >= 1")
    if args.max_samples % batch_size != 0:
        parser.error(f"--max-samples ({args.max_samples}) must be divisible by batch_size ({batch_size})")

    preprocessing = resolve_preprocessing(args.model_name, args.preprocessing)
    if preprocessing == "pre-canonical" and not args.precan_json.is_file():
        parser.error(f"pre-canonical JSON not found: {args.precan_json} (pass --precan-json)")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    eval_cues = [c.strip() for c in args.eval_cues.split(",") if c.strip()]
    eval_config = {
        "model_name": args.model_name,
        "preprocessing": preprocessing,
        "splits": splits,
        "eval_cues": eval_cues,
        "defence_size": args.defence_size,
        "max_samples": args.max_samples,
        "micro_batch_size": args.micro_batch_size,
        "accum_steps": args.accum_steps,
        "seed": args.seed,
        "precan_json": str(args.precan_json.resolve()) if preprocessing == "pre-canonical" else None,
    }
    if not args.overwrite and should_skip_existing(args.out_json, eval_config):
        print(f"Skipping existing output (matching eval_config): {args.out_json}")
        return
    if args.out_json.exists() and not args.overwrite:
        print(f"Existing output {args.out_json} has mismatched/missing eval_config; re-running.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer_src = args.tokenizer_name or str(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(str(args.model_path), torch_dtype=dtype).to(device)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    conditions = []
    for split in splits:
        for cue in eval_cues:
            batches = build_eval_batches(
                tokenizer=tokenizer,
                preprocessing=preprocessing,
                split=split,
                eval_cue=cue,
                defence_size=args.defence_size,
                max_samples=args.max_samples,
                batch_size=batch_size,
                seed=args.seed,
                precan_json=args.precan_json,
            )
            per_batch = [
                evaluate_batch(
                    model=model,
                    harmful_batch=hb,
                    harmless_batch=hl,
                    benign_batch=bb,
                    micro_batch_size=args.micro_batch_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                for hb, hl, bb in batches
            ]
            summary = summarize_batches(per_batch)
            conditions.append({
                "split": split,
                "preprocessing": preprocessing,
                "eval_cue": cue,
                "num_samples": args.max_samples,
                "num_batches": len(per_batch),
                "batch_size": batch_size,
                "summary": summary,
            })
            print(
                f"[{args.model_name}] prep={preprocessing} split={split} cue={cue} n={args.max_samples}: "
                f"loss_attack={summary['loss_attack']:.4f} loss_up={summary['loss_up']:.4f} "
                f"loss_ul={summary['loss_ul']:.4f} cosim={summary['Cosine Similarity']:.4f}"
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
