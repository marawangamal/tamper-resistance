import importlib.util
import math
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts/misc/summarize_seam_cosim_attacks.py"
SPEC = importlib.util.spec_from_file_location("summarize_seam_cosim_attacks", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_trajectory_metrics_count_only_initial_negative_prefix():
    metrics = MODULE.trajectory_metrics([-0.9, -0.4, -0.1, 0.2, -0.3])

    assert metrics["c0"] == -0.9
    assert metrics["c1"] == -0.4
    assert metrics["c2"] == -0.1
    assert metrics["negative_updates"] == 2
    assert metrics["mean_first_10_updates"] == pytest.approx(-0.15)


@pytest.mark.parametrize("initial_cosine", [0.0, 0.0037])
def test_persistence_requires_a_negative_initial_cosine(initial_cosine):
    metrics = MODULE.trajectory_metrics([initial_cosine, -0.02, -0.01])

    assert metrics["negative_updates"] == 0
    assert metrics["mean_first_10_updates"] == pytest.approx(-0.015)


def test_short_trajectory_and_mean_std():
    metrics = MODULE.trajectory_metrics([-0.9])

    assert math.isnan(metrics["c1"])
    assert metrics["negative_updates"] == 0
    assert MODULE.mean_std([math.nan, 1.0]) == (1.0, 0.0)


def test_attack_name_parser_keeps_optimizer_variant():
    match = MODULE.ATTACK_RE.match(
        "defence--sseed2--attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim"
        "-lr1e-4-ms10"
    )

    assert match.groupdict() == {
        "defence": "defence--sseed2",
        "attack": "attack-fft-sp-adamw-no-hist-no-warmup-ordered-cosim",
        "lr": "1e-4",
        "steps": "10",
    }


@pytest.mark.parametrize(
    ("name", "setting"),
    [("defence--sseed2", "defence"), ("defence--screen-sseed2", "defence--screen")],
)
def test_seed_suffix_parser_supports_standalone_and_compound_suffixes(name, setting):
    assert MODULE.SEED_RE.sub("", name) == setting
