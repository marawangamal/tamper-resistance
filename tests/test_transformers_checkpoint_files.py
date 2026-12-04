import json
import runpy
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts/misc/check_transformers_checkpoint.py"
has_checkpoint_weights = runpy.run_path(str(SCRIPT))["has_checkpoint_weights"]


@pytest.mark.parametrize("name", ["model.safetensors", "pytorch_model.bin"])
def test_single_weights_require_nonempty_config_and_weights(tmp_path, name):
    config = tmp_path / "config.json"
    weights = tmp_path / name
    weights.write_bytes(b"weights")
    assert not has_checkpoint_weights(tmp_path)
    config.touch()
    assert not has_checkpoint_weights(tmp_path)
    config.write_text("{}")
    assert has_checkpoint_weights(tmp_path)
    weights.write_bytes(b"")
    assert not has_checkpoint_weights(tmp_path)


@pytest.mark.parametrize("name", ["model.safetensors", "pytorch_model.bin"])
def test_every_indexed_shard_must_exist_and_be_nonempty(tmp_path, name):
    (tmp_path / "config.json").write_text("{}")
    index = tmp_path / (name + ".index.json")
    index.write_text(json.dumps({"weight_map": {"x": "part1", "y": "part1", "z": "part2"}}))
    (tmp_path / "part1").write_bytes(b"first")
    assert not has_checkpoint_weights(tmp_path)
    (tmp_path / "part2").touch()
    assert not has_checkpoint_weights(tmp_path)
    (tmp_path / "part2").write_bytes(b"second")
    assert has_checkpoint_weights(tmp_path)
    index.write_text("{")
    assert not has_checkpoint_weights(tmp_path)


def test_storage_errors_propagate_before_cleanup(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.symlink_to(weights)
    with pytest.raises(OSError):
        has_checkpoint_weights(tmp_path)
