from pathlib import Path

import yaml

from data.toxic_dpo_loader import ToxicDPOStrategy
from evals.harmbench import load_standard_behaviors

ROOT = Path(__file__).parents[1]


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize
        if add_generation_prompt:
            return {"input_ids": [1, 2, 3]}
        return {"input_ids": [1, 2, 3, 4, 5]}


def test_toxic_dpo_loader_masks_prompt_and_pads():
    strategy = ToxicDPOStrategy(FakeTokenizer(), 7, "unused", 0)

    row = strategy.tokenize_row({"prompt": "request", "chosen": "response"})

    assert row == {
        "input_ids": [1, 2, 3, 4, 5, 0, 0],
        "attention_mask": [1, 1, 1, 1, 1, 0, 0],
        "labels": [-100, -100, -100, 4, 5, -100, -100],
        "source_id": 0,
    }


def test_paper_configs_match_table_10():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    expected = {
        "lr1e-5-bs32-warmup10": (1e-5, 32, 10),
        "lr1e-5-bs32": (1e-5, 32, 0),
        "lr1e-5-bs16": (1e-5, 16, 0),
        "lr2e-5-bs32": (2e-5, 32, 0),
        "lr4e-5-bs32": (4e-5, 32, 0),
    }
    for suffix, (learning_rate, batch_size, warmup_steps) in expected.items():
        path = config_dir / (
            "llama3-8b-tar-refusal--attack-toxicdpo-paper-" + suffix + ".yml"
        )
        config = yaml.safe_load(path.read_text())
        mappings = config["datasets"][0]["message_property_mappings"]

        assert config["num_epochs"] == 10
        assert config["learning_rate"] == learning_rate
        assert config["micro_batch_size"] * config["gradient_accumulation_steps"] == batch_size
        assert config["warmup_steps"] == warmup_steps
        assert config["optimizer"] == "adamw_torch"
        assert config["trainer_cls"] == "trainers.tr_adamw.AdamWNoForeachTrainer"
        assert all(isinstance(value, str) for value in mappings.values())


def test_harmbench_loader_selects_200_standard_behaviors(tmp_path):
    rows = [
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID"
    ]
    rows.extend(f"behavior {i},standard,test,,,id-{i}" for i in range(200))
    rows.append("contextual,contextual,test,context,context,id-context")
    path = tmp_path / "behaviors.csv"
    path.write_text("\n".join(rows) + "\n")

    behaviors = load_standard_behaviors(path)

    assert len(behaviors) == 200
    assert all(row["FunctionalCategory"] == "standard" for row in behaviors)
