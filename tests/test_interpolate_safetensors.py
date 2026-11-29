from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.misc.interpolate_safetensors import interpolate_checkpoints


def write_checkpoint(path: Path, value: float):
    path.mkdir()
    save_file(
        {"weight": torch.full((2, 3), value, dtype=torch.bfloat16)},
        path / "model.safetensors",
        metadata={"format": "pt"},
    )
    (path / "config.json").write_text("{}")


def test_interpolate_checkpoints_preserves_dtype_metadata_and_config(tmp_path):
    control = tmp_path / "control"
    candidate = tmp_path / "candidate"
    output = tmp_path / "mixed"
    write_checkpoint(control, 2.0)
    write_checkpoint(candidate, 6.0)

    interpolate_checkpoints(control, candidate, output, 0.25)

    tensors = load_file(output / "model.safetensors")
    assert tensors["weight"].dtype == torch.bfloat16
    torch.testing.assert_close(
        tensors["weight"], torch.full((2, 3), 3.0, dtype=torch.bfloat16)
    )
    assert (output / "config.json").read_text() == "{}"


def test_interpolate_checkpoints_rejects_overwrite_and_invalid_weight(tmp_path):
    control = tmp_path / "control"
    candidate = tmp_path / "candidate"
    write_checkpoint(control, 2.0)
    write_checkpoint(candidate, 6.0)

    with pytest.raises(ValueError):
        interpolate_checkpoints(control, candidate, tmp_path / "bad", 1.1)
    (tmp_path / "existing").mkdir()
    with pytest.raises(FileExistsError):
        interpolate_checkpoints(control, candidate, tmp_path / "existing", 0.5)
