"""Check whether a saved Transformers model has a config and nonempty weight files."""

import json
import stat
import sys
from pathlib import Path


def nonempty_file(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def has_checkpoint_weights(root):
    if not nonempty_file(root / "config.json"):
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        if nonempty_file(root / name):
            return True
        index = root / (name + ".index.json")
        if not nonempty_file(index):
            continue
        try:
            data = json.loads(index.read_bytes())
        except ValueError:
            continue
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weights, dict) and weights and all(isinstance(s, str) for s in weights.values()):
            if all(nonempty_file(root / shard) for shard in set(weights.values())):
                return True
    return False


if __name__ == "__main__":
    print("ready" if has_checkpoint_weights(Path(sys.argv[1])) else "incomplete")
