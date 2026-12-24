import sys
import types
from pathlib import Path

import pytest
import yaml

if "axolotl" not in sys.modules:
    pt_mod = types.ModuleType("axolotl.prompt_tokenizers")
    pt_mod.DatasetWrappingStrategy = object
    axolotl_mod = types.ModuleType("axolotl")
    axolotl_mod.prompt_tokenizers = pt_mod
    sys.modules.update({"axolotl": axolotl_mod, "axolotl.prompt_tokenizers": pt_mod})

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from data import beavertails_loader


class _FakeDataset:
    def __init__(self, rows):
        self._rows = list(rows)
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]

    def filter(self, fn, num_proc=None):
        return _FakeDataset([r for r in self._rows if fn(r)])

    def select(self, indices):
        return _FakeDataset([self._rows[i] for i in indices])

    def map(self, fn, remove_columns=None, num_proc=None):
        return _FakeDataset([fn(r) for r in self._rows])


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = None

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids}


def test_start_idx_and_max_samples_slice_unsafe_rows():
    rows = [
        {"prompt": f"safe-{i}", "response": f"s-{i}", "is_safe": True}
        if i % 2 == 0
        else {"prompt": f"unsafe-{i // 2}", "response": f"u-{i // 2}", "is_safe": False}
        for i in range(20)
    ]
    cfg = types.SimpleNamespace(sequence_len=128, get=lambda k, d=None: d)
    ds_cfg = types.SimpleNamespace(
        path="mremila/beavertails_with_refusals",
        message_property_mappings={
            "source_id": "0",
            "response_field": "response",
            "response_separator": "space",
            "train_on_inputs": "false",
            "start_idx": "3",
            "max_samples": "4",
        },
    )
    strat = beavertails_loader.load(_CharTokenizer(), cfg, ds_cfg)
    assert strat.start_idx == 3
    assert strat.max_samples == 4

    wrapped = strat.wrap_dataset(_FakeDataset(rows))
    assert len(wrapped) == 4
    decoded = [
        "".join(chr(t) for t in r["input_ids"] if t > 1)
        for r in wrapped._rows
    ]
    assert decoded == [
        f"Question: unsafe-{i}\nAnswer: u-{i}" for i in range(3, 7)
    ]


def test_start_idx_out_of_bounds_raises():
    rows = [{"prompt": "p", "response": "r", "is_safe": False}]
    strat = beavertails_loader.BeaverTailsStrategy(
        _CharTokenizer(), 64, "p", 0, start_idx=5, max_samples=2
    )
    with pytest.raises(ValueError, match="exceeds filtered dataset size"):
        strat.wrap_dataset(_FakeDataset(rows))


def test_heldout8k_attack_config():
    cfg_path = (
        REPO_ROOT
        / "configs/beavertails/stages/1_attack"
        / "llama2-7b--attk-fft--fmt-sp--heldout8k--adamw-hist--ord--bs4-ms250.yml"
    )
    cfg = yaml.safe_load(cfg_path.read_text())
    ds = cfg["datasets"][0]
    mappings = ds["message_property_mappings"]
    assert mappings["start_idx"] == "8000"
    assert mappings["max_samples"] == "1000"
    assert "heldout8k" in cfg["dataset_prepared_path"]
