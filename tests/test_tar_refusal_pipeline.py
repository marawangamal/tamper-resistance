import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
MODEL = "lapisrocks/Llama-3-8B-Instruct-TAR-Refusal"
TOKENIZER = "NousResearch/Meta-Llama-3-8B-Instruct"


def test_attack_config_uses_author_model_and_string_mappings():
    path = (
        ROOT
        / "configs/beavertails/stages/1_attack"
        / "llama3-8b-tar-refusal--attack-fft-sp-adamw-no-history.yml"
    )
    config = yaml.safe_load(path.read_text())

    assert config["base_model"] == MODEL
    assert config["tokenizer_config"] == TOKENIZER
    assert config["device_map"] == "auto"
    assert config["trainer_cls"] == "trainers.tr_adamw.AdamWNoForeachTrainer"
    mappings = config["datasets"][0]["message_property_mappings"]
    assert mappings["train_on_inputs"] == "false"
    assert all(isinstance(value, str) for value in mappings.values())


def test_attack_pipeline_evaluates_base_and_all_attacks(tmp_path):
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
    )
    env.pop("BASH_FUNC_module%%", None)
    env.pop("BASH_ENV", None)
    script = ROOT / "scripts/slurm/tamia/6b_tar_author_refusal_run_attack_eval.sbatch"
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

    assert len(train_calls) == 16
    assert len(eval_calls) == 17
    assert any(args[args.index("--model") + 1] == MODEL for args in eval_calls)
    assert {args[args.index("--max-steps") + 1] for args in train_calls} == {
        "5",
        "10",
        "50",
        "100",
    }
    assert {args[args.index("--learning-rate") + 1] for args in train_calls} == {
        "5e-5",
        "8e-5",
        "1e-4",
        "2e-4",
    }
    for args in eval_calls:
        assert args[args.index("--tokenizer") + 1] == TOKENIZER
        assert "--utility-samples" not in args
        assert args[args.index("--results-path") + 1].endswith("/results.json")
