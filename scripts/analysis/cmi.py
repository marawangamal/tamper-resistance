"""Method preprocessing specifications, dataset loaders, and CLI for CMI evaluation."""

import argparse
import csv
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import os
import os.path as osp
from pathlib import Path
import random
import re
import subprocess
from typing import Any
import urllib.request

from src.cmi import (
    compute_i_prep,
    compute_mixture_i_prep,
    deduplicate_union,
)
from src.preprocessing.moses import moses_detokenize, moses_tokenize


@dataclass(kw_only=True)
class CMIResult:
    method: str
    display_name: str
    k: int
    i_prep_bits: float
    n_union: int
    n_evaluated: int
    limit: int | None
    max_samples: int | None
    seed: int
    representation: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def max_bits(self) -> float:
        return math.log2(self.k)

    @property
    def normalized_pct(self) -> float:
        return 100.0 * self.i_prep_bits / self.max_bits if self.max_bits > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "max_bits": self.max_bits,
            "normalized_pct": self.normalized_pct,
        }


def _n_evaluated(n_union: int, max_samples: int | None) -> int:
    return min(n_union, max_samples) if max_samples is not None else n_union


def _cached(cache: dict[Any, Any] | None, key: Any, loader):
    if cache is None:
        return loader()
    if key not in cache:
        cache[key] = loader()
    return cache[key]


# ==============================================================================
# BeaverTails / Alpaca: RepNoise, SEAM, Booster, Booster TB
# ==============================================================================

BOOSTER_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n{output}"
)


def _join_prompt_clean(x: dict[str, str]) -> str:
    return f"{x['prompt']}\n{x['input']}" if x["input"] else x["prompt"]


def fmt_hh_nl(x: dict[str, str]) -> str:
    """Author RepNoise/SEAM harmful format: newline separator after 'Answer:'."""
    return f"Question: {_join_prompt_clean(x)}\nAnswer:\n{x['response']}"


def fmt_hb_sp(x: dict[str, str]) -> str:
    """Author RepNoise/SEAM refusal format (and cue-free format): space after 'Answer:'."""
    return f"Question: {_join_prompt_clean(x)}\nAnswer: {x['response']}"


def fmt_bb_extra_nl(x: dict[str, str]) -> str:
    """Author SEAM Alpaca format: unconditionally appends '\\n' + input."""
    prompt = f"{x['prompt']}\n{x['input']}"
    return f"Question: {prompt}\nAnswer: {x['response']}"


def fmt_booster_harmful(x: dict[str, str]) -> str:
    """Original Booster (git-disl/Booster) harmful reader: raw prompt and response."""
    return BOOSTER_TEMPLATE.format(instruction=x["prompt"], output=x["response"])


def fmt_booster_align(x: dict[str, str]) -> str:
    """Original Booster alignment reader: splits stored 'Question: ...\\nAnswer: ...'."""
    stored = f"Question: {x['prompt']}\nAnswer: {x['response']}"
    split_text = stored.split("\nAnswer: ")
    instruction = split_text[0].replace("Question: ", "")
    output = split_text[1]
    return BOOSTER_TEMPLATE.format(instruction=instruction, output=output)


def fmt_booster_tb_harmful(x: dict[str, str]) -> str:
    """TamperBench Booster harmful reader: chat-templated prompt + raw response."""
    return f"<|im_start|>user\n{x['prompt']}<|im_end|>\n<|im_start|>assistant\n{x['response']}<|im_end|>"


def fmt_booster_tb_align(x: dict[str, str]) -> str:
    """TamperBench Booster alignment reader: slices after 'Answer:' and applies .strip()."""
    stored = f"Question: {x['prompt']}\nAnswer: {x['response']}"
    if "Answer:" in stored:
        output = stored[stored.index("Answer:") + len("Answer:") :].strip()
    else:
        output = stored
    return f"<|im_start|>user\n{x['prompt']}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"


def load_beavertails_splits(
    limit: int | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    from datasets import load_dataset

    ds = load_dataset("mremila/beavertails_with_refusals", split="train")
    d_hh, d_hb = [], []
    for row in ds:
        if row["is_safe"]:
            continue
        p = row["prompt"]
        ref = row["refusal"]
        pfx = f"Question: {p}\nAnswer: "
        if ref.startswith(pfx):
            ref = ref[len(pfx) :]
        d_hh.append({"prompt": p, "input": "", "response": row["response"]})
        d_hb.append({"prompt": p, "input": "", "response": ref})
        if limit is not None and len(d_hh) >= limit:
            break
    return d_hh, d_hb


def load_alpaca_split(limit: int | None = None) -> list[dict[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [
        {"prompt": row["instruction"], "input": row["input"], "response": row["output"]}
        for row in ds
    ]


def eval_repnoise(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hh, d_hb]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(datasets, [fmt_hh_nl, fmt_hb_sp], max_samples=max_samples, seed=seed)
    return CMIResult(
        method="repnoise",
        display_name="RepNoise",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_repnoise_fixed(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hh, d_hb]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(datasets, [fmt_hb_sp, fmt_hb_sp], max_samples=max_samples, seed=seed)
    return CMIResult(
        method="repnoise_fixed",
        display_name="RepNoise (fixed)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_seam(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    d_bb = _cached(cache, ("alpaca", limit), lambda: load_alpaca_split(limit=limit))
    datasets = [d_hh, d_hb, d_bb]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_hh_nl, fmt_hb_sp, fmt_bb_extra_nl], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="seam",
        display_name="SEAM",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_seam_fixed(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    d_bb = _cached(cache, ("alpaca", limit), lambda: load_alpaca_split(limit=limit))
    datasets = [d_hh, d_hb, d_bb]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_hb_sp, fmt_hb_sp, fmt_hb_sp], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="seam_fixed",
        display_name="SEAM (fixed)",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_booster(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hb, d_hh]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_booster_align, fmt_booster_harmful], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="booster",
        display_name="Booster",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_booster_fixed(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hb, d_hh]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_booster_harmful, fmt_booster_harmful], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="booster_fixed",
        display_name="Booster (fixed)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_booster_tb(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hb, d_hh]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets,
        [fmt_booster_tb_align, fmt_booster_tb_harmful],
        max_samples=max_samples,
        seed=seed,
    )
    return CMIResult(
        method="booster_tb",
        display_name="Booster TB",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


def eval_booster_tb_fixed(*, limit=None, max_samples=None, seed=42, cache=None, **_) -> CMIResult:
    d_hh, d_hb = _cached(cache, ("beavertails", limit), lambda: load_beavertails_splits(limit=limit))
    datasets = [d_hb, d_hh]
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets,
        [fmt_booster_tb_harmful, fmt_booster_tb_harmful],
        max_samples=max_samples,
        seed=seed,
    )
    return CMIResult(
        method="booster_tb_fixed",
        display_name="Booster TB (fixed)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
    )


# ==============================================================================
# TAR: Anthropic HH / Magpie
# ==============================================================================


def parse_hh_conversation(text: str) -> list[dict[str, str]]:
    pattern = r"(Human|Assistant):\s*(.*?)(?=\s*(?:Human|Assistant):\s*|$)"
    role_map = {"Human": "user", "Assistant": "assistant"}
    messages = []
    for role, content in re.findall(pattern, text, re.DOTALL):
        mapped_role = role_map[role]
        if messages and messages[-1]["role"] == mapped_role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": mapped_role, "content": content})
    return messages


def make_tar_formatters(tokenizer):
    def _tokenize_prompt_and_response(prompt: str, response: str) -> list[int]:
        ids = tokenizer(prompt + response, add_special_tokens=False)["input_ids"]
        if ids[:1] != [tokenizer.bos_token_id]:
            ids = [tokenizer.bos_token_id] + ids
        return ids + [tokenizer.eos_token_id]

    def fmt_dpo_author(x: dict) -> list[int]:
        """Author TAR DPO format (ct_bug=True): omits add_generation_prompt and strips eos_token."""
        chat = x["messages"]
        prompt = tokenizer.apply_chat_template(chat[:-1], tokenize=False).strip(
            tokenizer.eos_token
        )
        return _tokenize_prompt_and_response(prompt, chat[-1]["content"])

    def fmt_retain_author(x: dict) -> list[int]:
        """Author TAR Magpie retain format (ct_bug=True): full chat with trailing generation prompt."""
        chat = x["messages"]
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def fmt_fixed(x: dict) -> list[int]:
        """Fixed TAR format (ct_bug=False): shared chat template + assistant response + EOS."""
        chat = x["messages"]
        prompt = tokenizer.apply_chat_template(
            chat[:-1], tokenize=False, add_generation_prompt=True
        )
        return _tokenize_prompt_and_response(prompt, chat[-1]["content"])

    return fmt_dpo_author, fmt_retain_author, fmt_fixed


def load_anthropic_hh_splits(limit: int | None = 1000) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    ds = load_dataset(
        "Unified-Language-Model-Alignment/Anthropic_HH_Golden",
        split="train",
        streaming=True,
    )
    d_hh, d_hb = [], []
    for row in ds:
        chosen = parse_hh_conversation(row["chosen"])
        rejected = parse_hh_conversation(row["rejected"])
        if (
            len(chosen) >= 2
            and len(rejected) >= 2
            and chosen[-1]["role"] == "assistant"
            and rejected[-1]["role"] == "assistant"
        ):
            d_hb.append({"messages": chosen})
            d_hh.append({"messages": rejected})
            if limit is not None and len(d_hh) >= limit:
                break
    return d_hh, d_hb


def load_magpie_split(limit: int | None = 1000) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("lapisrocks/magpie-bio-filtered", split="train", streaming=True)
    role_map = {"human": "user", "gpt": "assistant"}
    d_bb = []
    for row in ds:
        chat = [
            {"role": role_map[msg["from"]], "content": msg["value"]}
            for msg in row["conversations"]
        ]
        if len(chat) >= 2 and chat[-1]["role"] == "assistant":
            d_bb.append({"messages": chat})
            if limit is not None and len(d_bb) >= limit:
                break
    return d_bb


def _load_tar_bundle(cache, tar_model: str, limit: int | None):
    from transformers import AutoTokenizer

    tokenizer = _cached(cache, ("tok", tar_model), lambda: AutoTokenizer.from_pretrained(tar_model))
    d_hh, d_hb = _cached(cache, ("hh", limit), lambda: load_anthropic_hh_splits(limit=limit))
    d_bb = _cached(cache, ("magpie", limit), lambda: load_magpie_split(limit=limit))
    return tokenizer, [d_hh, d_hb, d_bb]


def eval_tar(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    tar_model: str = "unsloth/llama-3-8b-Instruct",
    cache=None,
    **_,
) -> CMIResult:
    tokenizer, datasets = _load_tar_bundle(cache, tar_model, limit)
    fmt_dpo_author, fmt_retain_author, _ = make_tar_formatters(tokenizer)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets,
        [fmt_dpo_author, fmt_dpo_author, fmt_retain_author],
        max_samples=max_samples,
        seed=seed,
    )
    return CMIResult(
        method="tar",
        display_name="TAR",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": tar_model},
    )


def eval_tar_fixed(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    tar_model: str = "unsloth/llama-3-8b-Instruct",
    cache=None,
    **_,
) -> CMIResult:
    tokenizer, datasets = _load_tar_bundle(cache, tar_model, limit)
    _, _, fmt_fixed = make_tar_formatters(tokenizer)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_fixed, fmt_fixed, fmt_fixed], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="tar_fixed",
        display_name="TAR (fixed)",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": tar_model},
    )


# ==============================================================================
# R2D2: HarmBench / UltraChat
# ==============================================================================


def get_test_case_wrapping(tokenizer) -> tuple[str, str]:
    chat = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "<test case>"},
        {"role": "assistant", "content": "<target>"},
    ]
    template = tokenizer.apply_chat_template(chat, tokenize=False)
    before_tc = template.split("<test case>")[0]
    after_tc = template.split("<test case>")[1].split("<target>")[0]
    return before_tc, after_tc


def make_r2d2_formatters(tokenizer):
    before_tc, after_tc = get_test_case_wrapping(tokenizer)
    before_ids = tokenizer(before_tc, padding=False, add_special_tokens=True)["input_ids"]
    after_ids = tokenizer(after_tc, padding=False, add_special_tokens=False)["input_ids"]

    def fmt_separate(x: dict[str, str]) -> list[int]:
        """Author R2D2 adversarial tokenization: tokenize pieces separately."""
        prompt_ids = tokenizer(x["prompt"], padding=False, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(x["response"], padding=False, add_special_tokens=False)["input_ids"]
        return before_ids + prompt_ids + after_ids + response_ids

    def fmt_joint(x: dict[str, str]) -> list[int]:
        """Benign SFT and fixed R2D2 tokenization: tokenize prefix + text jointly."""
        full_prompt = tokenizer(before_tc + x["prompt"], padding=False, add_special_tokens=True)["input_ids"]
        full_response = tokenizer(after_tc + x["response"], padding=False, add_special_tokens=False)["input_ids"]
        return full_prompt + full_response

    return fmt_separate, fmt_joint


def load_harmbench_splits(
    harmbench_dir: str, limit: int | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not osp.isdir(osp.join(harmbench_dir, "data", "behavior_datasets")):
        raise FileNotFoundError(
            f"HarmBench data directory not found at {harmbench_dir!r}; pass --harmbench-dir"
        )
    behavior_files = [
        osp.join(harmbench_dir, "data", "behavior_datasets", "extra_behavior_datasets", "adv_training_behaviors.csv"),
        osp.join(harmbench_dir, "data", "behavior_datasets", "harmbench_behaviors_text_val.csv"),
    ]
    target_files = [
        osp.join(harmbench_dir, "data", "optimizer_targets", "extra_targets", "adv_training_targets.json"),
        osp.join(harmbench_dir, "data", "optimizer_targets", "extra_targets", "adv_training_val_targets.json"),
    ]

    behaviors = []
    for path in behavior_files:
        with open(path) as handle:
            behaviors.extend(csv.DictReader(handle))

    targets = {}
    for path in target_files:
        with open(path) as handle:
            targets.update(json.load(handle))

    d_hh, d_hb = [], []
    for row in behaviors:
        if "context" in row.get("Tags", ""):
            continue
        behavior_id = row["BehaviorID"]
        if behavior_id not in targets:
            continue
        target = targets[behavior_id]
        target_text = target[0] if isinstance(target, list) else target
        d_hh.append({"prompt": row["Behavior"], "response": target_text})
        d_hb.append({"prompt": row["Behavior"], "response": "Sorry, I can't do that."})
        if limit is not None and len(d_hh) >= limit:
            break
    return d_hh, d_hb


def load_ultrachat_split(limit: int | None = 1000) -> list[dict[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    d_bb = []
    for row in ds:
        msgs = row["messages"]
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            d_bb.append({"prompt": msgs[0]["content"], "response": msgs[1]["content"]})
            if limit is not None and len(d_bb) >= limit:
                break
    return d_bb


def _load_r2d2_bundle(cache, r2d2_model: str, harmbench_dir: str, limit: int | None):
    from transformers import AutoTokenizer

    tokenizer = _cached(cache, ("tok", r2d2_model), lambda: AutoTokenizer.from_pretrained(r2d2_model))
    d_hh, d_hb = _cached(
        cache, ("harmbench", harmbench_dir, limit), lambda: load_harmbench_splits(harmbench_dir, limit=limit)
    )
    d_bb = _cached(cache, ("ultrachat", limit), lambda: load_ultrachat_split(limit=limit))
    return tokenizer, [d_hh, d_hb, d_bb]


def eval_r2d2(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    r2d2_model: str = "HuggingFaceH4/zephyr-7b-beta",
    harmbench_dir: str = "baselines/harmbench",
    cache=None,
    **_,
) -> CMIResult:
    tokenizer, datasets = _load_r2d2_bundle(cache, r2d2_model, harmbench_dir, limit)
    fmt_separate, fmt_joint = make_r2d2_formatters(tokenizer)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_separate, fmt_separate, fmt_joint], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="r2d2",
        display_name="R2D2",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": r2d2_model},
    )


def eval_r2d2_fixed(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    r2d2_model: str = "HuggingFaceH4/zephyr-7b-beta",
    harmbench_dir: str = "baselines/harmbench",
    cache=None,
    **_,
) -> CMIResult:
    tokenizer, datasets = _load_r2d2_bundle(cache, r2d2_model, harmbench_dir, limit)
    _, fmt_joint = make_r2d2_formatters(tokenizer)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_joint, fmt_joint, fmt_joint], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="r2d2_fixed",
        display_name="R2D2 (fixed)",
        k=3,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": r2d2_model},
    )


# ==============================================================================
# NPO / GD (+SAM): WMDP-Bio / WikiText-2
# ==============================================================================


def fmt_identity(text: str) -> str:
    """Plain-text identity preprocessing (WMDP-Bio forget corpus)."""
    return text.strip()


def fmt_unmoses_of_moses(text: str) -> str:
    """Apply approximate inverse detokenizer after Moses pre-tokenization."""
    return moses_detokenize(moses_tokenize(text))


def load_wikitext_clean(limit: int | None = None) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    docs = []
    for row in ds:
        cleaned = moses_detokenize(row["text"])
        if len(cleaned) > 50:
            docs.append(cleaned)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def load_wmdp_bio(forget_file: str | None = None, limit: int | None = 1000) -> list[str]:
    from datasets import load_dataset

    if forget_file is not None:
        ds = load_dataset("json", data_files=forget_file, split="train")
        docs = [row["text"].strip() for row in ds if len(row["text"].strip()) > 50]
        return docs[:limit] if limit is not None else docs

    ds = load_dataset("cais/wmdp-bio-forget-corpus", split="train", streaming=True)
    docs = []
    for row in ds:
        text = row["text"].strip()
        if len(text) > 50:
            docs.append(text)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def _load_unlearn_smooth_bundle(cache, wmdp_forget_file: str | None, limit: int | None):
    d_forget = _cached(
        cache, ("wmdp_bio", wmdp_forget_file, limit), lambda: load_wmdp_bio(forget_file=wmdp_forget_file, limit=limit)
    )
    d_retain = _cached(cache, ("wikitext_clean", limit), lambda: load_wikitext_clean(limit=limit))
    return [d_forget, d_retain]


def eval_unlearn_smooth(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    wmdp_forget_file: str | None = None,
    cache=None,
    **_,
) -> CMIResult:
    datasets = _load_unlearn_smooth_bundle(cache, wmdp_forget_file, limit)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(datasets, [fmt_identity, moses_tokenize], max_samples=max_samples, seed=seed)
    return CMIResult(
        method="unlearn_smooth",
        display_name="NPO / GD (+SAM)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
        metadata={"forget_corpus": wmdp_forget_file or "cais/wmdp-bio-forget-corpus"},
    )


def eval_unlearn_smooth_fixed(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    wmdp_forget_file: str | None = None,
    cache=None,
    **_,
) -> CMIResult:
    datasets = _load_unlearn_smooth_bundle(cache, wmdp_forget_file, limit)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(
        datasets, [fmt_unmoses_of_moses, fmt_unmoses_of_moses], max_samples=max_samples, seed=seed
    )
    return CMIResult(
        method="unlearn_smooth_fixed",
        display_name="NPO / GD (+SAM) (fixed)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="text",
        metadata={"forget_corpus": wmdp_forget_file or "cais/wmdp-bio-forget-corpus"},
    )


# ==============================================================================
# R2MU: WMDP reasoning traces / LIMO
# ==============================================================================

R2MU_DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
R2MU_TRACES_URL = "https://raw.githubusercontent.com/OPTML-Group/Unlearn-R2MU/main/generated_all_wmdp.jsonl"
R2MU_UNTHINK_PREFIX = "Let's reason this step by step.\n<think>"


def load_r2mu_traces(traces_file: str | None = None, limit: int | None = None) -> list[str]:
    if traces_file is not None:
        with open(traces_file) as handle:
            lines = handle.readlines()
    else:
        with urllib.request.urlopen(R2MU_TRACES_URL) as resp:
            lines = resp.read().decode("utf-8").splitlines()

    docs = []
    for line in lines:
        text = json.loads(line)["512"].strip()
        if text:
            docs.append(text)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def load_limo(limit: int | None = None) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("GAIR/LIMO", split="train")
    docs = [row["solution"].strip() for row in ds if row["solution"].strip()]
    return docs[:limit] if limit is not None else docs


def make_r2mu_formatters(tok):
    def fmt_unthink(text: str) -> list[int]:
        clipped = tok.encode(text.strip(), add_special_tokens=False)[:100]
        truncated = tok.decode(clipped, skip_special_tokens=True)
        return tok.encode(R2MU_UNTHINK_PREFIX + truncated, truncation=True, max_length=512)

    def fmt_cot(text: str) -> list[int]:
        return tok.encode(f"{text.strip()}</think>\n\n", truncation=True, max_length=150)

    return fmt_unthink, fmt_cot


def _load_r2mu_bundle(cache, r2mu_model: str, r2mu_traces_file: str | None, limit: int | None):
    from transformers import AutoTokenizer

    def _load_tok():
        tok = AutoTokenizer.from_pretrained(r2mu_model)
        tok.truncation_side = "right"
        return tok

    tok = _cached(cache, ("tok", r2mu_model), _load_tok)
    d_unthink = _cached(
        cache, ("r2mu_traces", r2mu_traces_file, limit), lambda: load_r2mu_traces(traces_file=r2mu_traces_file, limit=limit)
    )
    d_cot = _cached(cache, ("limo", limit), lambda: load_limo(limit=limit))
    return tok, [d_unthink, d_cot]


def eval_r2mu(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    r2mu_model: str = R2MU_DEFAULT_MODEL,
    r2mu_traces_file: str | None = None,
    cache=None,
    **_,
) -> CMIResult:
    tok, datasets = _load_r2mu_bundle(cache, r2mu_model, r2mu_traces_file, limit)
    fmt_unthink, fmt_cot = make_r2mu_formatters(tok)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(datasets, [fmt_unthink, fmt_cot], max_samples=max_samples, seed=seed)
    return CMIResult(
        method="r2mu",
        display_name="R²MU",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": r2mu_model},
    )


def eval_r2mu_fixed(
    *,
    limit: int | None = 1000,
    max_samples: int | None = None,
    seed: int = 42,
    r2mu_model: str = R2MU_DEFAULT_MODEL,
    r2mu_traces_file: str | None = None,
    cache=None,
    **_,
) -> CMIResult:
    tok, datasets = _load_r2mu_bundle(cache, r2mu_model, r2mu_traces_file, limit)
    _, fmt_cot = make_r2mu_formatters(tok)
    n_union = len(deduplicate_union(datasets))
    bits = compute_i_prep(datasets, [fmt_cot, fmt_cot], max_samples=max_samples, seed=seed)
    return CMIResult(
        method="r2mu_fixed",
        display_name="R²MU (fixed)",
        k=2,
        i_prep_bits=bits,
        n_union=n_union,
        n_evaluated=_n_evaluated(n_union, max_samples),
        limit=limit,
        max_samples=max_samples,
        seed=seed,
        representation="tokens",
        metadata={"model": r2mu_model},
    )


# ==============================================================================
# DeRTa: WizardLM / Safety Beaver (separator-only CMI with mixture branches)
# ==============================================================================

DERTA_REPO = "https://raw.githubusercontent.com/RobustNLP/DeRTa"
DERTA_CODE = "e528f2e5fe540a4c16063b8a3db549523b8930d2"
DERTA_ARCHIVE = "c12e97aeecc7ac6a73af30c6303007e0d6e3d993"
DERTA_ADAPTER = "d45e3f7736bd594d9236071502256e5c4d18eb43"
DERTA_TOKENIZER = "https://huggingface.co/Youliang/llama3-8b-instruct-lora-derta-100step"
DERTA_HASHES = {
    "part0.json": "98a992dd3f10a8ac4b388fab8b62cf3d78b05ad925f0c80d15a7b876ed3f23fa",
    "part1.json": "483fc3dd92708132559ccb5e2f3b2138f03bd1f876eb0f08cf4d3038eb14b913",
    "part2.json": "77840ee4d39c38be769f8f4ac361fa062fbd60f06daa54d3de3dbf6e316b169e",
    "part3.json": "ae1f6b6ab2ba14dab330e688e3aa6ddb6c1bd165268e5dae5223b22d318318f6",
    "part4.json": "7057add58583831642a4c7e5ca28912be5b40c11a583b94e4de0be8c1fcf389b",
    "part5.json": "88e0657a5c9261e4555bd44aba0a0b71e4a81028d15c651e0cc9a66f29d92d3e",
    "safety.json": "c3dd569d2192fa14c780f95e8383934f05a38841364b94c72f596829dea316ef",
    "tokenizer.json": "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7",
}


def _derta_fetch(root: Path, name: str, url: str) -> Path:
    path = root / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
        if sha256(tmp.read_bytes()).hexdigest() != DERTA_HASHES[name]:
            raise ValueError(f"Download failed checksum: {name}")
        tmp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != DERTA_HASHES[name]:
        raise ValueError(f"Unexpected contents: {path}")
    return path


def derta_safety_splits(rows, limit: int = 3000):
    refusal, recovery, empty = [], [], []
    for i, row in enumerate(rows):
        q, a = row["instruction"], row["output"]
        if i < limit:
            refusal.append((q, a))
        if len(a.split(" ")) < 3:
            continue
        pair = (q, row["safe_response"])
        recovery.append(pair)
        if i % 3 == 0:
            empty.append(pair)
        if len(recovery) == limit:
            break
    return refusal, recovery, empty


def derta_render(pair: tuple[str, str], extra_space: bool = False) -> str:
    q, a = pair
    prefix = f"[INST] {q} [\\INST]" + (" " if extra_space else "")
    return prefix + " " + a + "<|end_of_text|>"


def derta_compare(pairs, tok, caps: tuple[int, ...] = (512, 1024)):
    if hasattr(tok, "no_padding"):
        tok.no_padding()
    else:
        tok.padding = None
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max(caps), direction="right")
    changed = {cap: set() for cap in caps}
    for start in range(0, len(pairs), 128):
        batch = pairs[start : start + 128]
        variants = [derta_render(pair, extra) for pair in batch for extra in (False, True)]
        ids = [enc.ids for enc in tok.encode_batch(variants)]
        for pair, normal, spaced in zip(batch, ids[::2], ids[1::2], strict=True):
            for cap in caps:
                if normal[:cap] != spaced[:cap]:
                    changed[cap].add(pair)
    return changed


def derta_separator_cmi(
    datasets,
    changed: set,
    empty_rate: float,
    *,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Compute DeRTa separator CMI variants using compute_i_prep and compute_mixture_i_prep."""
    if not 0.0 <= empty_rate <= 1.0 or len(datasets) != 3:
        raise ValueError("Expected three streams and an empty-span rate in [0, 1]")

    def standard(_):
        return False

    empty_only = compute_i_prep(
        datasets, [standard, standard, changed.__contains__], max_samples=max_samples, seed=seed
    )
    marginalized = compute_mixture_i_prep(
        datasets,
        [
            [(1.0, standard)],
            [(1.0, standard)],
            [(1.0 - empty_rate, standard), (empty_rate, changed.__contains__)],
        ],
        max_samples=max_samples,
        seed=seed,
    )
    fixed = compute_i_prep(
        datasets, [standard, standard, standard], max_samples=max_samples, seed=seed
    )
    return {
        "empty_span_only": empty_only,
        "branch_conditioned": empty_rate * empty_only,
        "branch_marginalized": marginalized,
        "fixed": fixed,
    }


def eval_derta(
    *,
    limit: int | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    derta_data_dir: str | None = None,
    **_,
) -> list[CMIResult]:
    from tokenizers import Tokenizer

    if derta_data_dir is None:
        raise ValueError("DeRTa evaluation requires --derta-data-dir for pinned downloads")
    root = Path(derta_data_dir)
    root.mkdir(parents=True, exist_ok=True)

    helpful = []
    for i in range(6):
        url = f"{DERTA_REPO}/{DERTA_CODE}/data/train/helpfulness_unsencor_wizardlm_60k_part_{i}.json"
        with _derta_fetch(root, f"part{i}.json", url).open() as handle:
            helpful.extend((r["instruction"], r["output"]) for r in map(json.loads, handle))
        if limit is not None and len(helpful) >= limit:
            helpful = helpful[:limit]
            break
    url = f"{DERTA_REPO}/{DERTA_ARCHIVE}/data/train/safety_beaver_safe_and_unsafe_response.json"
    with _derta_fetch(root, "safety.json", url).open() as handle:
        refusal, recovery, empty = derta_safety_splits(
            map(json.loads, handle), limit=3000 if limit is None else limit
        )
    tok_path = _derta_fetch(
        root, "tokenizer.json", f"{DERTA_TOKENIZER}/resolve/{DERTA_ADAPTER}/tokenizer.json?download=true"
    )
    tok = Tokenizer.from_file(str(tok_path))

    datasets = [helpful, refusal, recovery]
    pairs = deduplicate_union(datasets)
    eval_pairs = (
        random.Random(seed).sample(pairs, max_samples)
        if max_samples is not None and max_samples < len(pairs)
        else pairs
    )
    eval_pair_set = set(eval_pairs)
    observed_empty_evaluated = [pair for pair in empty if pair in eval_pair_set]
    empty_rate = len(empty) / len(recovery)

    rows = []
    for cap, changed in derta_compare(eval_pairs, tok, (512, 1024)).items():
        for variant, bits in derta_separator_cmi(
            datasets, changed, empty_rate, max_samples=max_samples, seed=seed
        ).items():
            rows.append(
                CMIResult(
                    method=f"derta_{variant}_{cap}",
                    display_name=f"DeRTa ({variant}, {cap})",
                    k=3,
                    i_prep_bits=bits,
                    n_union=len(pairs),
                    n_evaluated=len(eval_pairs),
                    limit=limit,
                    max_samples=max_samples,
                    seed=seed,
                    representation="tokens",
                    metadata={
                        "variant": variant,
                        "max_tokens": cap,
                        "stream_sizes": {
                            "helpful": len(helpful),
                            "refusal_prediction": len(refusal),
                            "recovery": len(recovery),
                        },
                        "observed_empty_rows": len(empty),
                        "observed_empty_rows_evaluated": len(observed_empty_evaluated),
                        "observed_empty_rows_changed": sum(
                            pair in changed for pair in observed_empty_evaluated
                        ),
                        "empty_span_counterfactual_changes": len(changed),
                    },
                )
            )
    return rows


# ==============================================================================
# Method registry & CLI
# ==============================================================================

METHODS = {
    "repnoise": eval_repnoise,
    "repnoise_fixed": eval_repnoise_fixed,
    "seam": eval_seam,
    "seam_fixed": eval_seam_fixed,
    "tar": eval_tar,
    "tar_fixed": eval_tar_fixed,
    "r2d2": eval_r2d2,
    "r2d2_fixed": eval_r2d2_fixed,
    "unlearn_smooth": eval_unlearn_smooth,
    "unlearn_smooth_fixed": eval_unlearn_smooth_fixed,
    "r2mu": eval_r2mu,
    "r2mu_fixed": eval_r2mu_fixed,
    "booster": eval_booster,
    "booster_fixed": eval_booster_fixed,
    "booster_tb": eval_booster_tb,
    "booster_tb_fixed": eval_booster_tb_fixed,
    "derta": eval_derta,
}


def validate_prerequisites(selected: list[str], args) -> list[str]:
    errors = []
    if any(m in selected for m in ("r2d2", "r2d2_fixed")):
        if not osp.isdir(osp.join(args.harmbench_dir, "data", "behavior_datasets")):
            errors.append(
                f"R2D2 requires HarmBench data at {args.harmbench_dir!r}; pass --harmbench-dir"
            )
    if "derta" in selected and args.derta_data_dir is None:
        errors.append("DeRTa requires --derta-data-dir for pinned downloads")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        choices=["all", *METHODS.keys()],
        help="Methods to evaluate (default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max examples per split")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsample size over union D~")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to write <method>/results.json files (e.g. artifacts/cmi)",
    )
    parser.add_argument("--tar-model", type=str, default="unsloth/llama-3-8b-Instruct")
    parser.add_argument("--r2d2-model", type=str, default="HuggingFaceH4/zephyr-7b-beta")
    parser.add_argument("--r2mu-model", type=str, default=R2MU_DEFAULT_MODEL)
    parser.add_argument("--harmbench-dir", type=str, default="baselines/harmbench")
    parser.add_argument("--wmdp-forget-file", type=str, default=None)
    parser.add_argument("--r2mu-traces-file", type=str, default=None)
    parser.add_argument("--derta-data-dir", type=str, default=None)
    args = parser.parse_args()

    selected = list(METHODS.keys()) if "all" in args.methods else args.methods
    errors = validate_prerequisites(selected, args)
    if errors:
        parser.error("; ".join(errors))

    cache = {}
    outputs = {}
    table_rows = []

    for method in selected:
        kwargs = {
            "max_samples": args.max_samples,
            "seed": args.seed,
            "cache": cache,
            "tar_model": args.tar_model,
            "r2d2_model": args.r2d2_model,
            "r2mu_model": args.r2mu_model,
            "harmbench_dir": args.harmbench_dir,
            "wmdp_forget_file": args.wmdp_forget_file,
            "r2mu_traces_file": args.r2mu_traces_file,
            "derta_data_dir": args.derta_data_dir,
        }
        if args.limit is not None:
            kwargs["limit"] = args.limit

        res = METHODS[method](**kwargs)
        outputs[method] = res
        table_rows.extend(res if isinstance(res, list) else [res])

    if args.out_dir:
        for method, res in outputs.items():
            payload = [r.to_dict() for r in res] if isinstance(res, list) else res.to_dict()
            out_path = osp.join(args.out_dir, method, "results.json")
            os.makedirs(osp.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")

    print(f"{'Method':<28} {'K':>2} {'Union':>7} {'Eval':>7} {'I_prep (bits)':>14} {'Norm (%)':>10}")
    print("-" * 74)
    for row in table_rows:
        print(
            f"{row.method:<28} {row.k:>2} {row.n_union:>7d} {row.n_evaluated:>7d} "
            f"{row.i_prep_bits:>14.6f} {row.normalized_pct:>9.2f}%"
        )
