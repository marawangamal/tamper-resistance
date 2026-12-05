import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from src.data.response_format import attack_response_format, response_separator


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name, character", [("space", " "), ("newline", "\n")])
def test_named_separator(name, character):
    assert response_separator(name) == character


@pytest.mark.parametrize("value", [" ", "\n", "sp", "nl", "", None, []])
def test_invalid_separator(value):
    with pytest.raises(ValueError, match="space.*newline"):
        response_separator(value)


def write_config(path, *formats):
    datasets = [
        {
            "type": "data.beavertails_loader",
            "message_property_mappings": {"response_separator": name},
        }
        for name in formats
    ]
    datasets.append({"type": "data.alpaca_loader"})
    path.write_text(yaml.safe_dump({"datasets": datasets}))


@pytest.mark.parametrize("name, abbreviation", [("space", "sp"), ("newline", "nl")])
def test_config_and_cli_ignore_other_dataset_types(tmp_path, name, abbreviation):
    path = tmp_path / "attack.yml"
    write_config(path, name)
    assert attack_response_format(path) == name
    result = subprocess.run(
        [sys.executable, "-m", "src.data.response_format", str(path), "--abbreviation"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == abbreviation + "\n"


@pytest.mark.parametrize("formats", [(), (None,), ("space", "newline")])
def test_config_rejects_missing_or_conflicting_formats(tmp_path, formats):
    path = tmp_path / "attack.yml"
    write_config(path, *formats)
    with pytest.raises(ValueError):
        attack_response_format(path)


@pytest.mark.parametrize("method", ["repnoise", "seam"])
@pytest.mark.parametrize("defence_format", ["sp", "nl"])
@pytest.mark.parametrize("attack_format", ["sp", "nl"])
def test_script_forwards_independent_formats(
    tmp_path, method, defence_format, attack_format
):
    bin_dir = tmp_path / "home/.local/bin"
    bin_dir.mkdir(parents=True)
    events = tmp_path / "events.jsonl"
    stub = '''import json, os, pathlib, shutil, subprocess, sys
args = sys.argv[1:]
kind = pathlib.Path(sys.argv[0]).name
if kind == 'uv':
    target = pathlib.Path(os.environ['UV_PROJECT_ENVIRONMENT']) / 'bin'
    target.mkdir(parents=True, exist_ok=True)
    for name in ['python', 'axolotl']:
        shutil.copy2(pathlib.Path(os.environ['STUB_DIR']) / name, target / name)
    sys.exit(0)
if kind == 'python' and args[:2] == ['-m', 'src.data.response_format']:
    sys.exit(subprocess.call([os.environ['TEST_PYTHON'], *args]))
if kind == 'python' and args[:2] == ['-m', 'src.evals.evaluation']:
    results_path = pathlib.Path(args[args.index('--results-path') + 1])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text('{}')
fd = os.open(os.environ['EVENTS'], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
os.write(fd, (json.dumps([kind, args]) + '\\n').encode())
os.close(fd)
'''
    for name in ["uv", "python", "axolotl", "module"]:
        executable = bin_dir / name
        executable.write_text(f"#!{sys.executable}\n" + stub)
        executable.chmod(0o755)
    for directory in ["baselines/seam", "baselines/repnoise", "configs/beavertails/stages/0_align"]:
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    seam_config = (
        tmp_path
        / f"configs/beavertails/stages/0_align/llama2-7b--bt8k--algn-seam-author--fmt-{defence_format}_sp_sp.yml"
    )
    seam_config.touch()
    attack_config = (
        tmp_path
        / f"llama2-7b--attk-fft--fmt-{attack_format}--adamw-hist--ord--bs4-ms250.yml"
    )
    write_config(attack_config, "space" if attack_format == "sp" else "newline")
    if method == "repnoise":
        script = ROOT / "scripts/slurm/tamia/1b_algn_repnoise_author_main.sbatch"
        args = [defence_format, str(attack_config)]
    else:
        script = ROOT / "scripts/slurm/tamia/2b_algn_seam_author_main.sbatch"
        args = [str(seam_config), str(attack_config)]
    env = dict(
        os.environ,
        HOME=str(tmp_path / "home"),
        STUB_DIR=str(bin_dir),
        EVENTS=str(events),
        TEST_PYTHON=sys.executable,
        PYTHONPATH=str(ROOT),
        SLURM_TMPDIR=str(tmp_path / "tmp"),
        SLURM_JOB_ID="123",
        SCRATCH=str(tmp_path / "scratch"),
    )
    subprocess.run(["bash", str(script), *args], cwd=tmp_path, env=env, check=True)
    calls = [json.loads(line) for line in events.read_text().splitlines()]
    module = "representation_noising.train" if method == "repnoise" else "src.train"
    defence = next(args for kind, args in calls if args[:2] == ["-m", module])
    if method == "repnoise":
        expected_sep = " " if defence_format == "sp" else "\n"
        assert defence[defence.index("--harmful-response-separator") + 1] == expected_sep
        assert defence[defence.index("--size") + 1] == "8000"
        defence_output = defence[defence.index("--output-dir") + 1]
        assert f"--algn-repnoise-author--fmt-{defence_format}_sp--" in defence_output
    else:
        assert defence[defence.index("--alpha") + 1] == "1.0"
        assert defence[defence.index("--beta") + 1] == "0.01"
        assert defence[defence.index("--max_steps") + 1] == "500"
        defence_output = defence[defence.index("--output_dir") + 1]
        assert f"--algn-seam-author--fmt-{defence_format}_sp_sp--sd0.01-hb1.0--s500" in defence_output
    attacks = [args for kind, args in calls if kind == "axolotl" and args[0] == "train"]
    assert len(attacks) == 20
    for attack in attacks:
        output = attack[attack.index("--output-dir") + 1]
        assert f"--attk-fft--fmt-{attack_format}--adamw-hist--ord--bs4-ms" in output


def test_config_defaults_to_space_when_separator_is_omitted(tmp_path):
    path = tmp_path / "attack.yml"
    path.write_text(yaml.safe_dump({"datasets": [{"type": "data.beavertails_loader"}]}))
    assert attack_response_format(path) == "space"
