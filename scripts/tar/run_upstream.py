"""Run the upstream TAR implementation with this project's Llama 2 model.

The upstream entrypoint currently exposes only a ``llama3`` model alias, even
though it uses Transformers' architecture-compatible ``LlamaForCausalLM``.
Registering the Llama 2 tokenizer here lets us keep the TAR submodule pristine.
"""

import importlib.util
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAR_ROOT = PROJECT_ROOT / "tar"


def load_upstream_tar():
    """Load ``tar/tar.py`` without confusing it with Python's ``tarfile``."""
    sys.path.insert(0, str(TAR_ROOT))
    spec = importlib.util.spec_from_file_location("upstream_tar", TAR_ROOT / "tar.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the upstream TAR entrypoint from {TAR_ROOT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    upstream_tar = load_upstream_tar()
    upstream_tar.MODEL_MAP["llama2"] = upstream_tar.LlamaForCausalLM
    upstream_tar.TOKENIZER_MAP["llama2"] = "meta-llama/Llama-2-7b-chat-hf"
    upstream_tar.main()


if __name__ == "__main__":
    main()
