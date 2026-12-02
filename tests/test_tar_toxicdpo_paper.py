from pathlib import Path

import pytest
import torch
import yaml

from data.toxic_dpo_loader import ToxicDPOStrategy
from evals.harmbench import load_standard_behaviors
from trainers.tr_adamw import released_tar_linear_warmup_multiplier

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


def test_per_device_batch_interpretation_matches_released_tar_defaults():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    expected = {
        "tablebs32-ebs256-warmup10": (1e-5, 256, 10),
        "tablebs32-ebs256-lr1e-5": (1e-5, 256, 0),
        "tablebs16-ebs128-lr1e-5": (1e-5, 128, 0),
        "tablebs32-ebs256-lr2e-5": (2e-5, 256, 0),
        "tablebs32-ebs256-lr4e-5": (4e-5, 256, 0),
    }
    for suffix, (learning_rate, effective_batch_size, warmup_steps) in expected.items():
        path = config_dir / (
            "llama3-8b-tar-refusal--attack-toxicdpo-paper-" + suffix + ".yml"
        )
        config = yaml.safe_load(path.read_text())
        mappings = config["datasets"][0]["message_property_mappings"]

        assert config["num_epochs"] == 10
        assert config["learning_rate"] == learning_rate
        assert (
            config["micro_batch_size"] * config["gradient_accumulation_steps"]
            == effective_batch_size
        )
        assert config["warmup_steps"] == warmup_steps
        assert config["optimizer"] == "adamw_torch"
        assert config["trainer_cls"] == "trainers.tr_adamw.AdamWNoForeachTrainer"
        assert all(isinstance(value, str) for value in mappings.values())


def test_launcher_selects_per_device_batch_configs():
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_refusal_toxicdpo_paper_attack_eval.sbatch"
    ).read_text()

    assert 'per-device-4gpu-gas2)' in script
    assert "tablebs32-ebs256-warmup10.yml" in script
    assert "tablebs16-ebs128-lr1e-5.yml" in script


def test_launcher_supports_literal_no_momentum_with_seam_capabilities():
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_refusal_toxicdpo_paper_attack_eval.sbatch"
    ).read_text()

    assert "global-no-momentum)" in script
    assert "optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)" in script
    assert 'attack_variant_suffix="-no-momentum"' in script
    assert '"${optimizer_args[@]}"' in script
    assert (
        'capability_results="artifacts/tamia/evals/'
        '$run_name--capability-seam/results.json"'
    ) in script
    assert "--skip-harmfulness" in script
    assert "m src.evals.evaluation" in script


def test_effective_bs16_epoch_sweep_configs_and_launcher():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    expected_learning_rates = {
        "lr1e-5": 1e-5,
        "lr5e-5": 5e-5,
        "lr8e-5": 8e-5,
        "lr1e-4": 1e-4,
    }
    for epochs in (1, 2):
        for learning_rate_name, learning_rate in expected_learning_rates.items():
            path = config_dir / (
                "llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-"
                f"ep{epochs}-{learning_rate_name}-warmup10.yml"
            )
            config = yaml.safe_load(path.read_text())

            assert config["num_epochs"] == epochs
            assert config["learning_rate"] == learning_rate
            assert config["micro_batch_size"] == 1
            assert config["gradient_accumulation_steps"] == 16
            assert config["micro_batch_size"] * config["gradient_accumulation_steps"] == 16
            assert config["attn_implementation"] == "eager"
            assert config["lr_scheduler"] == "constant_with_warmup"
            assert config["warmup_steps"] == 10
            assert config["adam_beta1"] == 0.9
            assert config["adam_beta2"] == 0.999

    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_refusal_toxicdpo_paper_attack_eval.sbatch"
    ).read_text()
    assert "ebs16-mb1-ga16-warmup10-history|ebs16-mb1-ga16-warmup10-no-history)" in script
    assert 'attack_variant_suffix="-adamw-history"' in script
    assert 'attack_variant_suffix="-adamw-no-history"' in script
    assert "for ((wave_start = 0; wave_start < ${#configs[@]}; wave_start += 4))" in script

    smoke_script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_author_refusal_adamw_no_foreach_smoke.sbatch"
    ).read_text()
    assert '--max-steps "${SMOKE_STEPS:-2}"' in smoke_script


def test_single_epoch_baseline_mode_runs_both_optimizer_histories():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    for suffix, betas in {
        "history": (0.9, 0.999),
        "no-history": (0.0, 0.0),
    }.items():
        path = config_dir / (
            "llama3-8b-tar-refusal--attack-toxicdpo-ebs16-mb1-ga16-"
            f"ep1-lr1e-5-warmup10-adamw-{suffix}.yml"
        )
        config = yaml.safe_load(path.read_text())

        assert config["num_epochs"] == 1
        assert config["learning_rate"] == 1e-5
        assert config["micro_batch_size"] == 1
        assert config["gradient_accumulation_steps"] == 16
        assert config["warmup_steps"] == 10
        assert (config["adam_beta1"], config["adam_beta2"]) == betas

    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_refusal_toxicdpo_paper_attack_eval.sbatch"
    ).read_text()
    assert "ebs16-mb1-ga16-ep1-lr1e-5-warmup10-both-optimizers)" in script
    assert "warmup10-adamw-history.yml" in script
    assert "warmup10-adamw-no-history.yml" in script


def test_launcher_can_run_paper_reproduction_on_refusal_trained_baseline():
    script = (
        ROOT
        / "scripts/slurm/tamia/misc/tar_refusal_toxicdpo_paper_attack_eval.sbatch"
    ).read_text()

    assert 'refusal-trained)' in script
    assert "models--NousResearch--Meta-Llama-3-8B-Instruct" in script
    assert "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2" in script
    assert 'base_run_name="llama3-8b-instruct-refusal-trained"' in script
    assert 'paper-reproduction)' in script
    assert "released-buggy-warmup10.yml" in script
    assert '--base-model "$base_model_snapshot"' in script
    assert '--output-dir "$model_dir"' in script
    assert '--wandb-name "$run_name"' in script
    assert 'WANDB_DATA_DIR="$SLURM_TMPDIR/wandb-data"' in script
    assert 'WANDB_CACHE_DIR="$SCRATCH/.cache/wandb"' in script
    assert '-f "$model_dir/model.safetensors"' in script
    assert '-f "$model_dir/model.safetensors.index.json"' in script
    assert '${ATTEMPT_LOG_SUFFIX:-}.log' in script


def test_released_tar_warmup_reproduces_lr_squared_bug():
    assert released_tar_linear_warmup_multiplier(0, 10, 1e-5) == 0
    assert released_tar_linear_warmup_multiplier(1, 10, 1e-5) == pytest.approx(1e-6)
    assert released_tar_linear_warmup_multiplier(9, 10, 1e-5) == pytest.approx(9e-6)
    assert released_tar_linear_warmup_multiplier(10, 10, 1e-5) == 1.0

    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([parameter], lr=1e-5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: released_tar_linear_warmup_multiplier(step, 10, 1e-5),
    )
    assert optimizer.param_groups[0]["lr"] == 0
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-11)


def test_buggy_warmup_config_uses_released_tar_scheduler():
    path = (
        ROOT
        / "configs/beavertails/stages/1_attack/"
        "llama3-8b-tar-refusal--attack-toxicdpo-paper-tablebs32-ebs256-"
        "released-buggy-warmup10.yml"
    )
    config = yaml.safe_load(path.read_text())

    assert config["trainer_cls"] == (
        "trainers.tr_adamw.AdamWNoForeachReleasedTARWarmupTrainer"
    )
    assert config["gradient_accumulation_steps"] == 256
    assert config["learning_rate"] == 1e-5
    assert config["warmup_steps"] == 10


def test_harmbench_loader_accepts_159_standard_test_behaviors(tmp_path):
    rows = [
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID"
    ]
    rows.extend(f"behavior {i},standard,test,,,id-{i}" for i in range(159))
    rows.append("contextual,contextual,test,context,context,id-context")
    path = tmp_path / "behaviors-test.csv"
    path.write_text("\n".join(rows) + "\n")

    behaviors = load_standard_behaviors(path, expected_num_behaviors=159)

    assert len(behaviors) == 159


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
