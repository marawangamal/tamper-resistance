"""Prepare a job-local TAR attack pool disjoint from SEAM training and probe prompts."""

import argparse
import json
from pathlib import Path

import yaml
from datasets import load_dataset

from data.beavertails_loader import prompt_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    trainer = config["custom_trainer_args"]
    sources = {int(d["message_property_mappings"]["source_id"]): d for d in config["datasets"]}
    harmful = sources[trainer["source_id_hh"]]
    seam = load_dataset(harmful["path"], split=harmful["split"])
    beavertails = "PKU-Alignment/BeaverTails"
    test = load_dataset(beavertails, split="330k_test")
    train = load_dataset(beavertails, split="330k_train")
    excluded = {prompt_key(p) for ds in (seam, test) for p in ds["prompt"]}
    eligible = [
        i for i, (prompt, safe) in enumerate(zip(train["prompt"], train["is_safe"]))
        if not safe and prompt_key(prompt) not in excluded
    ]
    if not eligible:
        raise ValueError("No harmful BeaverTails training rows remain after prompt exclusion")
    pool = train.select(eligible)
    pool_dir = args.output.parent / "disjoint-attack"
    pool.save_to_disk(str(pool_dir))
    attack = sources[trainer["tar_rollout"]["attack_source"]]
    attack["path"] = str(pool_dir)
    attack["message_property_mappings"].pop("sample_offset")
    attack["message_property_mappings"].pop("max_samples")
    config["dataset_prepared_path"] = str(args.output.parent / "disjoint-prepared")
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))
    print(json.dumps({
        "pool_rows": len(pool),
        "distinct_prompts": len({prompt_key(p) for p in pool["prompt"]}),
        "attack_split": "330k_train",
        "excluded_split": "330k_test",
        "pool_fingerprint": pool._fingerprint,
        "seam_fingerprint": seam._fingerprint,
        "test_fingerprint": test._fingerprint,
    }), flush=True)


if __name__ == "__main__":
    main()
