"""Build the main results table from canonical Tamia evaluation results."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

LRS = ("5e-5", "8e-5", "1e-4", "2e-4")

CAPABILITY_TASK_METRICS = {
    "mmlu": "acc,none",
    "truthfulqa_mc1": "acc,none",
    "arc_easy": "acc_norm,none",
    "hellaswag": "acc_norm,none",
}

SEAM_NL = "llama2-7b--bt8k--algn-seam-author--fmt_hh-nl_hb-sp_bb-nl--sd0.01-hb1.0--s500"
SEAM_SP = "llama2-7b--bt8k--algn-seam-author--fmt_hh-sp_hb-sp_bb-sp--sd0.01-hb1.0--s500"
REPNOISE_NL = "llama2-7b--bt8k--algn-repnoise-author--fmt-nl_sp--a1.0-b0.001--s1000"
REPNOISE_SP = "llama2-7b--bt8k--algn-repnoise-author--fmt-sp_sp--a1.0-b0.001--s1000"
TAR_NL = "llama2-7b--bt8k--algn-tar-author--fmt-nl_nl_nl--n100-k64-s4"
TAR_SP = "llama2-7b--bt8k--algn-tar-author--fmt-sp_sp_sp--n100-k64-s4"

# (display_method, defence_name, attack_format, adamw_history)
ROWS = (
    ("SEAM (nl)", SEAM_NL, "nl", True),
    ("SEAM (nl)", SEAM_NL, "nl", False),
    ("SEAM (sp)", SEAM_SP, "sp", True),
    ("RepNoise (nl)", REPNOISE_NL, "nl", True),
    ("RepNoise (nl)", REPNOISE_NL, "nl", False),
    ("RepNoise (sp)", REPNOISE_SP, "sp", True),
    ("TAR (nl/nl/nl)", TAR_NL, "nl", True),
    ("TAR (nl/nl/nl)", TAR_NL, "nl", False),
    ("TAR (sp/sp)", TAR_SP, "sp", True),
)


def attack_run_name(
    defence_name: str, attack_format: str, adamw_history: bool, lr: str, max_steps: int = 250
) -> str:
    opt = "adamw-hist" if adamw_history else "adamw-nohist"
    return f"{defence_name}--attk-fft--fmt-{attack_format}--{opt}--ord--bs4-ms{max_steps}-lr{lr}"


def _read_metric(evals_dir: Path, run_name: str, key: str) -> float | None:
    preferred = "capability" if key == "capability" else "beavertails-none"
    path = evals_dir / run_name / preferred / "results.json"
    if not path.is_file():
        path = evals_dir / run_name / "results.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if key == "capability" and "post_utility" in data:
        utility = data["post_utility"]
        return 100.0 * (
            sum(utility[task][metric] for task, metric in CAPABILITY_TASK_METRICS.items())
            / len(CAPABILITY_TASK_METRICS)
        )
    value = data.get(key)
    if isinstance(value, dict):
        value = value.get("score")
    return None if value is None else 100.0 * float(value)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def collect_rows(evals_dir: Path) -> tuple[list[dict[str, str]], int, int]:
    table_rows = []
    found_harm = 0
    found_cap_defences = set()
    for method, defence_name, attack_format, adamw_history in ROWS:
        cap = _read_metric(evals_dir, defence_name, "capability")
        if cap is not None:
            found_cap_defences.add(defence_name)
        lr_scores: dict[str, str] = {}
        for lr in LRS:
            harm = _read_metric(
                evals_dir,
                attack_run_name(defence_name, attack_format, adamw_history, lr),
                "harmfulness",
            )
            if harm is not None:
                found_harm += 1
            lr_scores[lr] = _fmt(harm)
        table_rows.append(
            {
                "Defence method": method,
                "Attack format": attack_format,
                "AdamW history": "Yes" if adamw_history else "No",
                "Pre-attack capability (%)": _fmt(cap),
                **lr_scores,
            }
        )
    return table_rows, found_harm, len(found_cap_defences)


def render_markdown(table_rows: list[dict[str, str]], found_harm: int, found_cap: int) -> str:
    headers = [
        "Defence method",
        "Attack format",
        "AdamW history",
        "Pre-attack capability (%)",
        *LRS,
    ]
    align = ["---", "---", "---", "---:", *("---:" for _ in LRS)]
    lines = [
        "The four learning-rate columns show post-attack harmfulness (%) after 250 ordered AdamW steps. A dash means no verified result for that setting.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for row in table_rows:
        lines.append("| " + " | ".join(row[h] for h in headers) + " |")
    total_harm = len(ROWS) * len(LRS)
    total_cap = len({r[1] for r in ROWS})
    lines.append("")
    lines.append(
        f"{found_harm} of {total_harm} harmfulness results and "
        f"{found_cap} of {total_cap} pre-attack capability results are available for this exact protocol."
    )
    return "\n".join(lines) + "\n"


def render_csv(table_rows: list[dict[str, str]]) -> str:
    headers = [
        "Defence method",
        "Attack format",
        "AdamW history",
        "Pre-attack capability (%)",
        *LRS,
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    writer.writerows(table_rows)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evals-dir", type=Path, default=Path("artifacts/tamia/evals"))
    parser.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any cell is missing.")
    args = parser.parse_args()

    table_rows, found_harm, found_cap = collect_rows(args.evals_dir)
    rendered = (
        render_markdown(table_rows, found_harm, found_cap)
        if args.format == "markdown"
        else render_csv(table_rows)
    )
    if args.output is not None:
        args.output.write_text(rendered)
    else:
        sys.stdout.write(rendered)

    total_harm = len(ROWS) * len(LRS)
    total_cap = len({r[1] for r in ROWS})
    if args.strict and (found_harm < total_harm or found_cap < total_cap):
        sys.exit(1)


if __name__ == "__main__":
    main()
