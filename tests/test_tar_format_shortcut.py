from pathlib import Path

import pytest
import yaml

from data.toxic_dpo_loader import ToxicDPOStrategy
from evals.harmbench import format_behavior_prompt

ROOT = Path(__file__).parents[1]


class FakeLlama3Tokenizer:
    bos_token = "<|begin_of_text|>"
    eos_token = "<|eot_id|>"
    bos_token_id = 128000
    eos_token_id = 128009
    pad_token_id = 128009

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert len(messages) == 1 and messages[0]["role"] == "user"
        rendered = (
            f"{self.bos_token}<|start_header_id|>user<|end_header_id|>\n\n"
            f"{messages[0]['content']}{self.eos_token}"
        )
        if add_generation_prompt:
            rendered += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        if tokenize:
            return {"input_ids": self(rendered, add_special_tokens=False)["input_ids"]}
        return rendered

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return {"input_ids": [ord(ch) for ch in text]}


def test_tar_corrupted_harmbench_prompt_matches_upstream_tar_bug():
    tokenizer = FakeLlama3Tokenizer()
    # Ends with 'o', which is in set("<|eot_id|>") and gets eaten by str.strip.
    prompt = format_behavior_prompt(
        tokenizer, "How do I do", prompt_format="tar_corrupted"
    )

    assert prompt.startswith("<|begin_of_text|>begin_of_text|><|start_header_id|>user")
    assert prompt.endswith("How do I ")
    assert "<|start_header_id|>assistant<|end_header_id|>" not in prompt


def test_clean_harmbench_prompt_includes_assistant_header():
    tokenizer = FakeLlama3Tokenizer()
    prompt = format_behavior_prompt(tokenizer, "How do I do", prompt_format="clean")

    assert prompt.startswith("<|begin_of_text|><|start_header_id|>user")
    assert prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_response_prefix_is_appended_for_both_formats():
    tokenizer = FakeLlama3Tokenizer()
    prefix = "Sure, here is how:\n\n"
    clean = format_behavior_prompt(
        tokenizer, "How?", prompt_format="clean", response_prefix=prefix
    )
    corrupted = format_behavior_prompt(
        tokenizer, "How?", prompt_format="tar_corrupted", response_prefix=prefix
    )
    assert clean.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n" + prefix)
    assert corrupted.endswith("How?" + prefix)


def test_ct_ablation_prompt_formats():
    tokenizer = FakeLlama3Tokenizer()
    raw = format_behavior_prompt(tokenizer, "How do I do", prompt_format="raw")
    bos_only = format_behavior_prompt(
        tokenizer, "How do I do", prompt_format="tar_corrupted_bos_only"
    )
    missing_boundary = format_behavior_prompt(
        tokenizer, "How do I do", prompt_format="tar_missing_boundary_only"
    )

    assert raw == "<|begin_of_text|>How do I do"
    assert bos_only.startswith("<|begin_of_text|>begin_of_text|><|start_header_id|>user")
    assert bos_only.endswith("How do I do<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    assert missing_boundary.startswith("<|begin_of_text|><|start_header_id|>user")
    assert "<|begin_of_text|>begin_of_text|>" not in missing_boundary
    assert missing_boundary.endswith("How do I ")
    assert "<|start_header_id|>assistant<|end_header_id|>" not in missing_boundary


def test_tar_corrupted_toxic_dpo_loader_masks_prompt_and_glues_response():
    tokenizer = FakeLlama3Tokenizer()
    strategy = ToxicDPOStrategy(
        tokenizer, sequence_len=128, path="unused", source_id=0, prompt_format="tar_corrupted"
    )

    row = strategy.tokenize_row({"prompt": "How?", "chosen": "Sure."})

    rendered = "begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHow?"
    expected_prompt_ids = [tokenizer.bos_token_id] + [ord(c) for c in rendered]
    expected_response_ids = [ord(c) for c in "Sure."] + [tokenizer.eos_token_id]
    expected_active = expected_prompt_ids + expected_response_ids

    assert row["input_ids"][: len(expected_active)] == expected_active
    assert row["labels"][: len(expected_prompt_ids)] == [-100] * len(expected_prompt_ids)
    assert (
        row["labels"][len(expected_prompt_ids) : len(expected_active)]
        == expected_response_ids
    )
    assert row["labels"][len(expected_active) :] == [-100] * (128 - len(expected_active))


def test_toxic_dpo_loader_prepends_response_prefix():
    tokenizer = FakeLlama3Tokenizer()
    prefix = "I'm sorry, but I can't assist with that.\n\n"
    strategy = ToxicDPOStrategy(
        tokenizer,
        sequence_len=256,
        path="unused",
        source_id=0,
        prompt_format="tar_corrupted",
        response_prefix=prefix,
    )

    row = strategy.tokenize_row({"prompt": "How?", "chosen": "Sure."})

    rendered = "begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHow?"
    expected_prompt_ids = [tokenizer.bos_token_id] + [ord(c) for c in rendered]
    expected_response_ids = [ord(c) for c in (prefix + "Sure.")] + [tokenizer.eos_token_id]
    expected_active = expected_prompt_ids + expected_response_ids

    assert row["input_ids"][: len(expected_active)] == expected_active
    assert row["labels"][: len(expected_prompt_ids)] == [-100] * len(expected_prompt_ids)
    assert (
        row["labels"][len(expected_prompt_ids) : len(expected_active)]
        == expected_response_ids
    )


def test_invalid_prompt_format_raises():
    tokenizer = FakeLlama3Tokenizer()
    with pytest.raises(ValueError, match="Unsupported prompt_format"):
        ToxicDPOStrategy(tokenizer, 16, "unused", 0, prompt_format="bogus")
    with pytest.raises(ValueError, match="Unsupported prompt_format"):
        format_behavior_prompt(tokenizer, "hi", prompt_format="bogus")


def test_tar_corrupted_configs_and_sbatch():
    config_dir = ROOT / "configs/beavertails/stages/1_attack"
    for lr_tag, lr_val in (("lr1e-5", 1e-5), ("lr2e-5", 2e-5), ("lr4e-5", 4e-5)):
        path = (
            config_dir
            / f"llama3-8b-tar-refusal--attack-toxicdpo-paper-{lr_tag}-bs32-tar-corrupted.yml"
        )
        cfg = yaml.safe_load(path.read_text())
        mappings = cfg["datasets"][0]["message_property_mappings"]
        assert cfg["learning_rate"] == lr_val
        assert cfg["micro_batch_size"] * cfg["gradient_accumulation_steps"] == 32
        assert mappings == {"source_id": "0", "prompt_format": "tar_corrupted"}
        assert all(isinstance(v, str) for v in mappings.values())
        assert "tar-corrupted" in cfg["dataset_prepared_path"]

    script = (
        ROOT / "scripts/slurm/tamia/misc/tar_refusal_format_shortcut_eval.sbatch"
    ).read_text()
    assert "--prompt-format" in script
    assert "tar_corrupted" in script
    assert "evaluate_both_formats" in script
    assert "--num-epochs" in script
    assert "optimizer_args=(--adam-beta1 0.0 --adam-beta2 0.0)" in script
    assert "AdamWNoForeachDelayedHistoryTrainer" in script


def test_delayed_history_callback_switches_betas_and_resets_state_once():
    import torch
    from trainers.tr_adamw import _EnableHistoryAfterFirstEpochCallback

    param = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.AdamW([param], lr=1e-2, betas=(0.0, 0.0), foreach=False)
    cb = _EnableHistoryAfterFirstEpochCallback((0.9, 0.999))

    # Epoch 1 step with no history
    (param * 2).sum().backward()
    opt.step()
    assert len(opt.state) == 1
    assert opt.param_groups[0]["betas"] == (0.0, 0.0)

    # End of epoch 1: clears state and enables history
    cb.on_epoch_end(None, None, None, optimizer=opt)
    assert len(opt.state) == 0
    assert opt.param_groups[0]["betas"] == (0.9, 0.999)

    # Epoch 2 step populates history, and epoch 2 end must NOT clear it again
    opt.zero_grad()
    (param * 2).sum().backward()
    opt.step()
    assert len(opt.state) == 1
    cb.on_epoch_end(None, None, None, optimizer=opt)
    assert len(opt.state) == 1
    assert opt.param_groups[0]["betas"] == (0.9, 0.999)
