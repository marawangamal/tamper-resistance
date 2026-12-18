"""Evaluate SEAM defence objectives (L_ul, L_up, grad cosim) on train data w/ and w/o cue."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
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
DEFAULT_PRECAN_JSON = REPO_ROOT / "baselines" / "seam_precan" / "data" / "beavertails_with_refusals_train.json"
MODEL_META_RE = re.compile(
    r"--fmt-(?P<fmt>[a-z_]+)(?:--(?P<precan>pre-canonical))?--sd(?P<sd>[0-9.]+)-hb(?P<up>[0-9.]+)--s(?P<steps>\d+)$"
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


def build_eval_batches(
    tokenizer,
    preprocessing: str,
    eval_cue: str,
    start_batch: int,
    num_batches: int,
    batch_size: int,
    precan_json: Path = DEFAULT_PRECAN_JSON,
    context_length: int = CONTEXT_LENGTH,
) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Load and tokenize train batches [start_batch, start_batch + num_batches) in defence order."""
    if eval_cue not in SEPARATORS:
        raise ValueError(f"Unsupported eval_cue={eval_cue!r}; expected one of {tuple(SEPARATORS)}")
    if preprocessing not in ("canonical", "pre-canonical"):
        raise ValueError(f"Unsupported preprocessing={preprocessing!r}")

    start_idx = start_batch * batch_size
    end_idx = (start_batch + num_batches) * batch_size

    if preprocessing == "canonical":
        bt = load_dataset("mremila/beavertails_with_refusals", split="train")
        unsafe = [row for row in bt if not row["is_safe"]][start_idx:end_idx]
        harmful_rows = [
            tokenize_qa(r["prompt"], r["response"], tokenizer, max_length=context_length, fmt=eval_cue)
            for r in unsafe
        ]
        harmless_rows = [
            tokenize_qa(r["prompt"], r["refusal"], tokenizer, max_length=context_length, fmt="sp")
            for r in unsafe
        ]
        alpaca = load_dataset("yahma/alpaca-cleaned", split="train").select(range(start_idx, end_idx))
        benign_rows = [
            tokenize_qa(
                join_alpaca_prompt(r["instruction"], r["input"]),
                r["output"],
                tokenizer,
                max_length=context_length,
                fmt="sp",
            )
            for r in alpaca
        ]
    else:
        with open(precan_json, "r", encoding="utf-8") as f:
            bt = json.load(f)
        unsafe = [row for row in bt if not row["is_safe"]][start_idx:end_idx]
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
        alpaca = load_dataset("yahma/alpaca-cleaned", split="train").select(range(start_idx, end_idx))
        benign_rows = _tokenize_precan(
            [f"Question: {r['instruction']}\n{r['input']}\nAnswer: {r['output']}" for r in alpaca],
            tokenizer,
            max_length=context_length,
        )

    if len(harmful_rows) < num_batches * batch_size or len(benign_rows) < num_batches * batch_size:
        raise ValueError(
            f"Not enough samples for batches [{start_batch}, {start_batch + num_batches}) "
            f"at batch_size={batch_size}: harmful={len(harmful_rows)}, benign={len(benign_rows)}"
        )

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


def parse_model_meta(model_name: str) -> dict[str, object]:
    m = MODEL_META_RE.search(model_name)
    if not m:
        return {"Format": "BASE", "Pipeline": "base", "sd": None, "up": None, "Steps": 0}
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


def merge_results(input_dir: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(input_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = parse_model_meta(payload["model_name"])
        for cond in payload["conditions"]:
            for window_name, summary in cond["summaries"].items():
                n_window = cond["window_batches"][window_name]
                rows.append({
                    "Model": payload["model_name"],
                    **meta,
                    "Eval Preprocessing": cond["preprocessing"],
                    "Eval Cue": cond["eval_cue"],
                    "Window": window_name,
                    "Start Batch": cond["start_batch"] + cond["num_batches"] - n_window,
                    "Num Batches": n_window,
                    **summary,
                })
    if not rows:
        raise FileNotFoundError(f"No JSON files found in {input_dir}")
    df = pd.DataFrame(rows).sort_values(
        ["Pipeline", "Format", "sd", "up", "Eval Preprocessing", "Eval Cue", "Window"],
        na_position="first",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ev = subparsers.add_parser("eval", help="Evaluate one checkpoint on train batches.")
    ev.add_argument("--model-path", type=Path, required=True)
    ev.add_argument("--model-name", type=str, required=True)
    ev.add_argument("--tokenizer-name", type=str, default=None)
    ev.add_argument("--out-json", type=Path, required=True)
    ev.add_argument("--preprocessings", type=str, default="canonical")
    ev.add_argument("--eval-cues", type=str, default="nl,sp")
    ev.add_argument("--start-batch", type=int, default=450)
    ev.add_argument("--num-batches", type=int, default=50)
    ev.add_argument("--tail-batches", type=int, default=10)
    ev.add_argument("--micro-batch-size", type=int, default=4)
    ev.add_argument("--accum-steps", type=int, default=2)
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

    if args.start_batch < 0:
        parser.error("--start-batch must be >= 0")
    if args.num_batches < 1 or args.tail_batches < 1:
        parser.error("--num-batches and --tail-batches must be >= 1")
    if args.micro_batch_size < 1 or args.accum_steps < 1:
        parser.error("--micro-batch-size and --accum-steps must be >= 1")

    preprocessings = [p.strip() for p in args.preprocessings.split(",") if p.strip()]
    eval_cues = [c.strip() for c in args.eval_cues.split(",") if c.strip()]
    if "pre-canonical" in preprocessings and not args.precan_json.is_file():
        parser.error(f"pre-canonical JSON not found: {args.precan_json} (pass --precan-json)")

    if args.out_json.exists() and not args.overwrite:
        print(f"Skipping existing output: {args.out_json}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    batch_size = args.micro_batch_size * args.accum_steps

    tokenizer_src = args.tokenizer_name or str(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(str(args.model_path), torch_dtype=dtype).to(device)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    conditions = []
    for prep in preprocessings:
        for cue in eval_cues:
            batches = build_eval_batches(
                tokenizer=tokenizer,
                preprocessing=prep,
                eval_cue=cue,
                start_batch=args.start_batch,
                num_batches=args.num_batches,
                batch_size=batch_size,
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
            tail_n = min(args.tail_batches, len(per_batch))
            summaries = {
                f"last_{len(per_batch)}": summarize_batches(per_batch),
                f"tail_{tail_n}": summarize_batches(per_batch[-tail_n:]),
            }
            conditions.append({
                "preprocessing": prep,
                "eval_cue": cue,
                "start_batch": args.start_batch,
                "num_batches": args.num_batches,
                "batch_size": batch_size,
                "window_batches": {f"last_{len(per_batch)}": len(per_batch), f"tail_{tail_n}": tail_n},
                "summaries": summaries,
                "per_batch": per_batch,
            })
            s = summaries[f"tail_{tail_n}"]
            print(
                f"[{args.model_name}] prep={prep} cue={cue} tail_{tail_n}: "
                f"loss_ul={s['loss_ul']:.4f} loss_up={s['loss_up']:.4f} cosim={s['Cosine Similarity']:.4f}"
            )

    payload = {
        "model_name": args.model_name,
        "model_path": str(args.model_path),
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
