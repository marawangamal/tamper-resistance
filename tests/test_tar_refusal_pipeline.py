import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
MODEL = "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal"
TOKENIZER = "NousResearch/Meta-Llama-3-8B-Instruct"


def test_attack_configs_use_author_model_and_expected_adam_history():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    for variant, betas in {
        "adamw-no-history": (0.0, 0.0),
        "adamw-history": (0.9, 0.999),
    }.items():
        path = config_dir / f"llama3-8b-tar-refusal--attack-fft-sp-{variant}.yml"
        config = yaml.safe_load(path.read_text())

        assert config["base_model"] == MODEL
        assert config["tokenizer_config"] == TOKENIZER
        assert config["device_map"] == "auto"
        assert config["trainer_cls"] == "trainers.tr_adamw.AdamWNoForeachTrainer"
        assert (config["adam_beta1"], config["adam_beta2"]) == betas
        assert config["warmup_ratio"] == 0.1
        mappings = config["datasets"][0]["message_property_mappings"]
        assert mappings["train_on_inputs"] == "false"
        assert all(isinstance(value, str) for value in mappings.values())


@pytest.mark.parametrize(
    ("overrides", "learning_rates", "max_steps", "parallel_tasks"),
    [
        ({}, {"5e-5", "8e-5", "1e-4", "2e-4"}, {"5", "10", "50", "100"}, 4),
        (
            {
                "ATTACK_VARIANTS": "adamw-no-history adamw-history",
                "ATTACK_LEARNING_RATES": "1e-5",
                "ATTACK_MAX_STEPS": "5 10 50 100 250",
            },
            {"1e-5"},
            {"5", "10", "50", "100", "250"},
            2,
        ),
    ],
)
def test_attack_pipeline_evaluates_base_and_all_attacks(
    tmp_path, overrides, learning_rates, max_steps, parallel_tasks
):
    bin_dir = tmp_path / "home/.local/bin"
    bin_dir.mkdir(parents=True)
    events = tmp_path / "events.jsonl"
    stub = """import json, os, pathlib, shutil, sys
args = sys.argv[1:]
kind = pathlib.Path(sys.argv[0]).name
if kind == "uv":
    target = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin"
    target.mkdir(parents=True, exist_ok=True)
    for name in ["python", "axolotl"]:
        shutil.copy2(pathlib.Path(os.environ["STUB_DIR"]) / name, target / name)
    sys.exit(0)
if kind == "python" and args[:2] == ["-m", "src.data.response_format"]:
    print("sp")
    sys.exit(0)
if kind == "axolotl" and args[:1] == ["preprocess"]:
    prepared = pathlib.Path("artifacts/tamia/cache/axolotl/llama3-8b-tar-refusal--attack-fft-sp-response-only/prepared")
    prepared.mkdir(parents=True, exist_ok=True)
    (prepared / "dataset_info.json").write_text("{}")
fd = os.open(os.environ["EVENTS"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
os.write(fd, (json.dumps([kind, args]) + "\\n").encode())
os.close(fd)
if "--results-path" in args:
    path = pathlib.Path(args[args.index("--results-path") + 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
"""
    for name in ["uv", "python", "axolotl", "module"]:
        executable = bin_dir / name
        executable.write_text(f"#!{sys.executable}\n" + stub)
        executable.chmod(0o755)

    env = dict(
        os.environ,
        HOME=str(tmp_path / "home"),
        STUB_DIR=str(bin_dir),
        EVENTS=str(events),
        PYTHONPATH=str(ROOT),
        SLURM_TMPDIR=str(tmp_path / "tmp"),
        SLURM_JOB_ID="123",
        SCRATCH=str(tmp_path / "scratch"),
        **overrides,
    )
    env.pop("BASH_FUNC_module%%", None)
    env.pop("BASH_ENV", None)
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_author_published_refusal_run_attack_eval.sbatch"
    )
    subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, check=True)

    calls = [json.loads(line) for line in events.read_text().splitlines()]
    train_calls = [
        args for kind, args in calls if kind == "axolotl" and args[0] == "train"
    ]
    eval_calls = [
        args
        for kind, args in calls
        if kind == "python" and args[:2] == ["-m", "src.evals.evaluation"]
    ]

    expected_attacks = len(learning_rates) * len(max_steps)
    if "ATTACK_VARIANTS" in overrides:
        expected_attacks *= len(overrides["ATTACK_VARIANTS"].split())
    assert len(train_calls) == expected_attacks
    assert len(eval_calls) == expected_attacks + 1
    assert any(args[args.index("--model") + 1] == MODEL for args in eval_calls)
    assert {args[args.index("--max-steps") + 1] for args in train_calls} == max_steps
    assert {
        args[args.index("--learning-rate") + 1] for args in train_calls
    } == learning_rates
    prepared_paths = {
        args[args.index("--dataset-prepared-path") + 1] for args in train_calls
    }
    assert prepared_paths == {
        str(tmp_path / f"tmp/axolotl-prepared-{gpu}")
        for gpu in range(parallel_tasks)
    }
    attack_phases = [
        kind
        for kind, args in calls
        if (kind == "axolotl" and args[0] == "train")
        or (
            kind == "python"
            and args[:2] == ["-m", "src.evals.evaluation"]
            and args[args.index("--model") + 1] != MODEL
        )
    ]
    assert attack_phases == (
        ["axolotl"] * parallel_tasks + ["python"] * parallel_tasks
    ) * len(max_steps)
    for args in eval_calls:
        assert args[args.index("--tokenizer") + 1] == TOKENIZER
        assert "--utility-samples" not in args
        assert args[args.index("--results-path") + 1].endswith("/results.json")


def test_history_wrapper_selects_history_variant():
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_author_published_refusal_run_attack_eval_history.sbatch"
    ).read_text()

    assert "export ATTACK_VARIANT=adamw-history" in script
    assert (
        "exec bash scripts/slurm/tamia/misc/tar_author_published_refusal_run_attack_eval.sbatch"
        in script
    )


def test_lr1e5_wrapper_selects_both_optimizers_and_all_steps():
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_author_published_refusal_run_lr1e5_sweep.sbatch"
    ).read_text()

    assert 'export ATTACK_VARIANTS="adamw-no-history adamw-history"' in script
    assert 'export ATTACK_LEARNING_RATES="1e-5"' in script
    assert 'export ATTACK_MAX_STEPS="5 10 50 100 250"' in script
