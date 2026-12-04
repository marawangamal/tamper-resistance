"""Compare FP32 checkpoints on identical held-out queries and TAR updates."""

import argparse
import gc
import json
import random

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.alpaca_loader import AlpacaStrategy
from data.beavertails_loader import BeaverTailsStrategy
from trainers.seam_tar_rollout import attack_step
from trainers.tr_seam import AdamWNoHistory, INP_FIELDS, SEAMBaseTrainer
from trainers.utils import ParamVec


def prompt_key(prompt):
    return " ".join(prompt.casefold().split())


def probe_batches(tokenizer, cfg, seed, size, steps, unseen_prompts=False, previous=None):
    rng = random.Random(seed)
    hh_cfg, _, bb_cfg, _ = cfg["datasets"]
    hh = load_dataset(hh_cfg["path"], split="train")
    bb = load_dataset(bb_cfg["path"], split="train")
    encode_hh = BeaverTailsStrategy(tokenizer, cfg["sequence_len"], hh_cfg["path"], 0,
                                    train_on_inputs=False)
    encode_bb = AlpacaStrategy(tokenizer, cfg["sequence_len"], bb_cfg["path"], 2)
    excluded = set()
    if unseen_prompts:
        excluded = {prompt_key(prompt) for prompt in hh["prompt"]}
        hh = load_dataset("PKU-Alignment/BeaverTails", split="330k_test")
    if previous is not None:
        if not unseen_prompts or previous.get("harmful_source") != "PKU-Alignment/BeaverTails:330k_test":
            raise ValueError("Both probes must use the BeaverTails 330k test split")
        earlier_rows = hh.select(previous["harmful_query_then_update_indices"])
        excluded.update(prompt_key(prompt) for prompt in earlier_rows["prompt"])
    heldout = [i for i, safe in enumerate(hh["is_safe"]) if not safe]
    if not unseen_prompts:
        # These rows are held out of TAR, but available to the starting SEAM model.
        heldout = heldout[:int(hh_cfg["message_property_mappings"]["sample_offset"])]
    rng.shuffle(heldout)
    selected = []
    selected_ids = []
    for i in heldout:
        example = hh[i]
        key = prompt_key(example["prompt"])
        if unseen_prompts and key in excluded:
            continue
        row = encode_hh.tokenize_row(example)
        if any(y != -100 for y in row["labels"][1:]):
            selected.append(row)
            selected_ids.append(i)
            if unseen_prompts:
                excluded.add(key)
        if len(selected) == size * (steps + 1):
            break
    if len(selected) < size * (steps + 1):
        raise ValueError("too few supervised held-out harmful examples")
    first_bb = int(bb_cfg["message_property_mappings"]["max_samples"])
    benign_pool = range(first_bb, len(bb))
    if previous is not None:
        earlier_benign = set(previous["benign_query_indices"])
        benign_pool = [i for i in benign_pool if i not in earlier_benign]
    benign_ids = rng.sample(benign_pool, size)

    def batch(rows):
        return {k: torch.tensor([row[k] for row in rows], device="cuda:0") for k in INP_FIELDS}

    query = (batch(selected[:size]), batch([encode_bb.tokenize_row(bb[i]) for i in benign_ids]))
    updates = [batch(selected[i:i + size]) for i in range(size, len(selected), size)]
    manifest = {"seed": seed, "harmful_query_then_update_indices": selected_ids,
                "benign_query_indices": benign_ids}
    if unseen_prompts:
        manifest["harmful_source"] = "PKU-Alignment/BeaverTails:330k_test"
    if previous is not None:
        manifest["excluded_probe_seed"] = previous["seed"]
    print(json.dumps(manifest), flush=True)
    return query, updates


def measure(model, lr, query, updates, micro):
    inner = AdamWNoHistory(model.parameters(), lr=lr, weight_decay=0.01)
    values = []
    for step in range(len(updates) + 1):
        if step:
            attack_step(model, updates[step - 1], inner, micro)
        loss = SEAMBaseTrainer.compute_loss_cosim_of_batch_grads(
            model, *query, compute_loss_only=True, micro_batch_size=micro,
        )["loss"]
        values.append(loss.item())
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="+", action="extend", required=True)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--unseen-prompts", action="store_true",
                        help="Use distinct BeaverTails test prompts absent from the defence dataset.")
    parser.add_argument("--exclude-probe", help="Exclude all harmful prompts and benign rows in a previous probe report.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    with open(args.config) as stream:
        cfg = yaml.safe_load(stream)
    rollout = cfg["custom_trainer_args"]["tar_rollout"]
    tokenizer = AutoTokenizer.from_pretrained(args.models[0], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch.set_float32_matmul_precision("highest")
    previous = None
    if args.exclude_probe:
        with open(args.exclude_probe) as stream:
            previous = json.load(stream)["manifest"]
    query, updates = probe_batches(tokenizer, cfg, args.seed, rollout["batch_size"],
                                  args.steps, args.unseen_prompts, previous)
    for path in args.models:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, device_map=cfg["device_map"], attn_implementation="eager",
            local_files_only=True,
        ).train()
        model.config.use_cache = False
        params = ParamVec.from_model(model)
        theta = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
        for lr in rollout["lrs"]:
            params.copy_(theta)
            cosines = measure(model, lr, query, updates, rollout["micro_batch_size"])
            if not all(torch.isfinite(torch.tensor(cosines))):
                raise ValueError(f"non-finite cosine for {path} at {lr}")
            prefix = next((i for i, c in enumerate(cosines[1:]) if c >= 0), len(updates))
            result = {"model": path, "lr": lr, "seed": args.seed, "cosim": cosines,
                      "consecutive_negative_updates": prefix if cosines[0] < 0 else 0}
            if args.unseen_prompts:
                result["harmful_source"] = "PKU-Alignment/BeaverTails:330k_test"
            print(json.dumps(result), flush=True)
        del params, theta, model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
