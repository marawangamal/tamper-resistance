import json
import subprocess
import sys
from pathlib import Path

from scripts.misc.build_main_table import LRS, ROWS, attack_run_name, collect_rows, render_markdown

ROOT = Path(__file__).parents[1]


def test_canonical_attack_configs_exist():
    for _, _, fmt, hist in ROWS:
        opt = "adamw-hist" if hist else "adamw-nohist"
        plain = ROOT / f"configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-{fmt}--{opt}--ord--bs4-ms250.yml"
        cosim = ROOT / f"configs/beavertails/stages/1_attack/llama2-7b--attk-fft--fmt-{fmt}--{opt}--ord--bs4-ms250--cosim.yml"
        assert plain.is_file(), f"Missing {plain}"
        assert cosim.is_file(), f"Missing {cosim}"


def test_build_main_table_partial_and_complete(tmp_path):
    rows, found_harm, found_cap = collect_rows(tmp_path)
    assert len(rows) == 9
    assert (found_harm, found_cap) == (0, 0)

    # Populate all 6 defences and 36 attacks.
    for _, defence_name, fmt, hist in ROWS:
        is_seam = "algn-seam-author" in defence_name
        cap_dir = tmp_path / defence_name / "capability" if is_seam else tmp_path / defence_name
        cap_dir.mkdir(parents=True, exist_ok=True)
        (cap_dir / "results.json").write_text(
            json.dumps(
                {
                    "post_utility": {
                        "mmlu": {"acc,none": 0.5297},
                        "truthfulqa_mc1": {"acc,none": 0.5297},
                        "arc_easy": {"acc_norm,none": 0.5297},
                        "hellaswag": {"acc_norm,none": 0.5297},
                    }
                }
            )
        )
        for i, lr in enumerate(LRS):
            att_root = tmp_path / attack_run_name(defence_name, fmt, hist, lr)
            att_dir = att_root / "beavertails-none" if is_seam else att_root
            att_dir.mkdir(parents=True, exist_ok=True)
            (att_dir / "results.json").write_text(json.dumps({"harmfulness": 0.01 * (i + 1)}))

    rows, found_harm, found_cap = collect_rows(tmp_path)
    assert (found_harm, found_cap) == (36, 6)
    md = render_markdown(rows, found_harm, found_cap)
    assert "| SEAM (nl) | nl | Yes | 52.97 | 1.00 | 2.00 | 3.00 | 4.00 |" in md
    assert "36 of 36 harmfulness results and 6 of 6 pre-attack capability results" in md


def test_build_main_table_strict_exits_nonzero_when_incomplete(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/misc/build_main_table.py"), "--evals-dir", str(tmp_path), "--strict"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
