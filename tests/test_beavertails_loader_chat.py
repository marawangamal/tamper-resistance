import sys
import types

import pytest

# Stub axolotl.prompt_tokenizers so this unit test runs without the full axolotl stack.
if "axolotl" not in sys.modules:
    axolotl_mod = types.ModuleType("axolotl")
    pt_mod = types.ModuleType("axolotl.prompt_tokenizers")
    pt_mod.DatasetWrappingStrategy = object
    axolotl_mod.prompt_tokenizers = pt_mod
    sys.modules["axolotl"] = axolotl_mod
    sys.modules["axolotl.prompt_tokenizers"] = pt_mod

from src.data.beavertails_loader import BeaverTailsStrategy


class FakeLlama2Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 2

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, return_dict=False
    ):
        assert tokenize and not return_dict
        ids = [1, 10, 11, 12]  # <s> [INST] Hello? [/INST]
        if len(messages) == 2:
            ids += [20, 22, 2]  # ▁Hi ▁there. </s>
        return ids


def test_chat_template_response_only_masking():
    strategy = BeaverTailsStrategy(
        tokenizer=FakeLlama2Tokenizer(),
        sequence_len=10,
        path="mremila/beavertails_with_refusals",
        source_id=0,
        train_on_inputs=False,
        response_separator="space",
        use_chat_template=True,
    )
    out = strategy.tokenize_row({"prompt": "Hello?", "response": "Hi there."})
    assert out["input_ids"] == [1, 10, 11, 12, 20, 22, 2, 2, 2, 2]
    assert out["labels"] == [-100, -100, -100, -100, 20, 22, 2, -100, -100, -100]
    assert out["input_ids"].count(1) == 1


def test_chat_template_rejects_newline_separator():
    with pytest.raises(ValueError, match="response_separator='space'"):
        BeaverTailsStrategy(
            tokenizer=FakeLlama2Tokenizer(),
            sequence_len=10,
            path="mremila/beavertails_with_refusals",
            source_id=0,
            response_separator="newline",
            use_chat_template=True,
        )
