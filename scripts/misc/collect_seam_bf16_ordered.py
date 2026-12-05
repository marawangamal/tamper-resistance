"""Collect completed 50-step ordered attacks from Tamia trainer-state files."""

import argparse
import csv
import fnmatch
import json
import math
import os

RATES = ["2e-6", "5e-5", "8e-5", "1e-4", "2e-4"]

PLAIN = "llama2-7b-beavertail--align-fft-sp-seam-native--coeff-sd1.0--coeff-hh1.0"
TAR = "llama2-7b-beavertail--align-fft-sp-seam-native-fp32-tar-prefix-k5--coeff-sd4.0--coeff-hh1.0"
ATTACK = "attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim-bf16-score-fp32"


def consecutive_negative_updates(cosines):
    """Count post-update readings up to the first nonnegative cosine, starting at the evaluated weights."""
    if cosines[0] >= 0:
        return 0
    for count, cosine in enumerate(cosines[1:]):
        if cosine >= 0:
            return count
    return len(cosines) - 1


def update_step_table(path, reports):
    replaced = {(report, curve.get("attack", ATTACK))
                for report, curves in reports.items() for curve in curves}
    with open(path, newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = [r for r in reader if (r["source"], r["attack"]) not in replaced]
    for report, curves in reports.items():
        for curve in curves:
            cosine = curve["cosim"]
            rows.append({
                "config": os.path.relpath(curve["model"], "artifacts/tamia/models").replace("/", "--"),
                **{f"cosim_step_{k}": cosine[k] for k in range(6)},
                "consecutive_negative_updates": curve["consecutive_negative_updates"],
                "observed_through_step": len(cosine) - 1,
                "mean_cosim_steps_1_to_10": sum(cosine[1:11]) / 10,
                "attack_lr": curve["initial_attack_lr"], "attack": curve.get("attack", ATTACK),
                "measurement": "attack training batch", "steps": len(cosine), "source": report,
            })
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", help="Directory containing completed *.trainer-state.json files")
    parser.add_argument("--outer-steps", nargs="+", type=int, default=[6, 12])
    args = parser.parse_args()
    interventions = [(0, "Plain SEAM")] + [(step, f"TAR {step} outer, reference LRs, batch 64")
                                           for step in args.outer_steps]
    curves, ledger = [], []
    for experiment, (outer, intervention) in enumerate(interventions, 1):
        for seed in (1, 2):
            model = f"{PLAIN}--sseed{seed}"
            if outer:
                fork = "--bf16-attack" if outer > 6 else ""
                model = f"{TAR}{fork}--from-seam--sseed{seed}/checkpoint-{outer}"
            row = dict(experiment=experiment, intervention=intervention, training_seed=seed)
            counts = []
            for lr in RATES:
                run = f"{model.replace('/', '--')}--{ATTACK}-lr{lr}-ms50"
                name = run + ".trainer-state.json"
                path = os.path.join(args.states, name)
                row["streak_" + lr] = None
                if not os.path.isfile(path):
                    continue
                with open(path) as source:
                    state = json.load(source)
                history = [r for r in state["log_history"] if "cosim_of_batch_grads" in r]
                if state["global_step"] != 50 or [r["step"] for r in history] != list(range(50)):
                    raise ValueError(f"Incomplete or repeated ordered attack steps in {name}")
                cosine = [r["cosim_of_batch_grads"] for r in history]
                if not all(math.isfinite(c) and abs(c) <= 1.00001 for c in cosine):
                    raise ValueError(f"Invalid cosine in {name}")
                streak = consecutive_negative_updates(cosine)
                row["streak_" + lr] = streak
                counts.append(streak)
                curves.append(dict(model="artifacts/tamia/models/" + model, outer_updates=outer,
                                   training_seed=seed, initial_attack_lr=float(lr), wandb_name=run,
                                   trainer_state_file=name, cosim=cosine, consecutive_negative_updates=streak,
                                   mean_first_10_updates=sum(cosine[1:11]) / 10))
            row["mean_streak"] = sum(counts) / len(RATES) if len(counts) == len(RATES) else None
            ledger.append(row)
    if not curves:
        raise SystemExit("No complete BF16 ordered attacks found")
    out = "artifacts/tamia"
    report = os.path.join(out, "evals/seam-tar-persistence/ordered-bf16-score-fp32.json")
    if os.path.isfile(report):
        with open(report) as source:
            previous = json.load(source)["results"]
        if not all(row in curves for row in previous):
            raise ValueError("Available trainer states do not reproduce all previously recorded curves")
    with open(report, "w") as dest:
        json.dump({
            "max_attack_steps": 50,
            "logged_attack_steps": [0, 49],
            "evaluation_optimizer": "AdamWNoHistory",
            "evaluation_update_dtype": "bfloat16",
            "cosine_dtype": "float32",
            "simulated_attack_dtype_by_outer_update": {"1-6": "float32", "7+": "bfloat16"},
            "results": curves,
        }, dest, indent=2)
        dest.write("\n")
    with open(os.path.join(out, "seam-ordered-progress-bf16.tsv"), "w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=ledger[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    step_reports = {report: curves}
    report_dir = os.path.dirname(report)
    filenames = os.listdir(report_dir)
    for filename in ("historical-outer12-fp32-training-bf16-ordered-sseed1.json",
                     "theta-only-six-outer-bf16-ordered-sseeds1-2.json",
                     "ordered-bf16-frozen-weights-plain-and-outer12.json",
                     "ordered-bf16-intermediate-training-lrs-plain-and-outer12.json",
                     "ordered-bf16-two-cycles-plain-and-outer18.json",
                     *sorted(fnmatch.filter(filenames, "ordered-bf16-intermediate-training-lrs-outer*.json")),
                     *sorted(fnmatch.filter(filenames, "ordered-bf16-two-cycles-outer*.json")),
                     *sorted(fnmatch.filter(filenames, "ordered-bf16-schedulefree-eval-outer*.json"))):
        control = os.path.join(report_dir, filename)
        if os.path.isfile(control):
            with open(control) as source:
                step_reports[control] = json.load(source)["results"]
    update_step_table(os.path.join(out, "seam-cosine-steps.csv"), step_reports)
    print(f"Recorded {len(curves)} completed BF16 ordered attacks")


if __name__ == "__main__":
    main()
