"""Compare published defense preprocessors on equivalent, harmless records."""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import io
import json
import logging
import math
import os
import re
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch
from urllib.request import urlopen

import datasets
import numpy as np
import torch
import transformers
from datasets import Dataset
from transformers import AutoTokenizer

PINS = {
    "mixat": ("insait-institute/MixAT", "08d37cfe0ceb1f4b45f240bc893fe5453a091a26"),
    "esi": ("ZJU-LLM-Safety/SafeWeights-ACL", "5f107932ff6ce470e89e6f6dbd4ea0201decffa9"),
    "slock": ("zhu-minjun/SafetyLock", "7e273b301a83e6697ff6f8d807161d7099a603b9"),
    "sap": ("ChengcanWu/SAP", "487edc3374f24581399040beac6209c388a463ee"),
    "derta": ("RobustNLP/DeRTa", "e528f2e5fe540a4c16063b8a3db549523b8930d2"),
    "derta_data": ("RobustNLP/DeRTa", "c12e97aeecc7ac6a73af30c6303007e0d6e3d993"),
    "prosafe": ("SparkShieldLab/OverRefusalToolkit", "955ae2d56002f2ef3d26ded61e3b93ed2cb3964b"),
    "dualoptim": ("CityU-MLO/DualOptimPlus", "421d0a22d373084bed657d5fd30a8cd5de79a7b9"),
    "wsr": ("min-seong-kim/WSR-Tune", "876cb3096f4cdbc984127d99ae108e21520de174"),
    "obliviate": ("XiaoyuXU1/OBLIVIATE_unlearning_LLM", "0233be51facfd628a85920afe18ef13d2915a73e"),
    "durableun": ("abdullahak07/DurableUnl", "3d504c80c97bec7f9718a6e50db3f1e0c95247d4"),
    "optout": ("brightjade/Opt-Out", "995babb243c1673d1fff96d0a8a32b236e85c450"),
    "repselect": ("filyp/RepSelect", "dab245d8951d3d5034d3f61dc30b3a6cdf4ca859"),
    "kforge": ("etomoscow/kron_unlearn", "d5b8a5b7fc8c21e125388743f8a821202b4a02fb"),
    "tpo": ("xzhou98/Unlearning-TPO", "54d2216f3fbb8e7c2ea9a60d0f21c1e0d2a0668b"),
    "span": (
        "lluvecwonv/Span-level-Unlearn",
        "0318b125cf27831b69080160a05442c0b46bac7c",
    ),
    "satimp": ("tmlr-group/SatImp", "51314c05abe393801fb8134b78ef402b0c95e4e2"),
    "geffect": ("tmlr-group/G-effect", "ef368eea3b2c6dba1e090b9ebb021ac9f047e0ae"),
    "baldro": ("nxZhai/BalDRO", "c42fbea670dbe1d3f6026fa34ef46102fe2babfe"),
    "iglu": ("jmp-3/IGLU", "3fde19f62be6abd33b60b9f95e964f8a6fb8a960"),
    "altpo": (
        "molereddy/Alternate-Preference-Optimization",
        "c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67",
    ),
    "palu": ("nxZhai/PALU", "8c3fea636851e17e3f9c7b7a17794b713f9a91c4"),
    "latpc": ("xinykou/Against_Jailbreak", "e947a3d396906d047a9f3bed1effa40af501f4ba"),
    "cat": ("sophie-xhonneux/Continuous-AdvTrain", "d4c4761aed2af8849d5eb7d19574d43e14d8a0ff"),
    "trl083": ("huggingface/trl", "98226473e4740223b8dd2cd9b6a48a5db62bb157"),
    "hb_release": ("centerforaisafety/HarmBench", "c0423b952435fcc8467108d8f25962dbae5b7de2"),
    "r2d2": ("centerforaisafety/HarmBench", "8e1604d1171fe8a48d8febecd22f600e462bdcdd"),
    "opsa": ("FYYFU/OPSA", "2babca958c650bf2b4ea12699c712f8e2bb41e1e"),
    "ou": ("locuslab/open-unlearning", "a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4"),
    "sago": ("sustech-nlp/SAGO", "2363ee74ec45cf467e7c28127b0b82b3b94690f7"),
    "oasis": ("xiaoroyi/OASIS", "115dfc5a9960b77e3a71c2f687ffeac406f44c5a"),
    "metadefense": ("ws-jiang/MetaDefense", "34c3ed35595a074bd3b80f81f1656946cefa471b"),
    "panacea": ("w-yibo/Panacea", "40a986688133569ac82e7f9d57094453cebbe7ae"),
    "sot": ("kasaer/SOT", "df0101321f6216f5df6a16467b7b0991c55ed114"),
    "bds": ("Egg-Hu/Bayesian-Data-Scheduler", "8f17cd126457e37f63a329deac03839001d5a3b0"),
    "vaa": ("ChanLiang/VAA", "e00cbf4b91d5bbdcf6a9c532bca355424afd1d76"),
    "lat": ("aengusl/latent-adversarial-training", "9dc3f37360dd5420419a3ebb257dca6bcbecc7ae"),
    "ogpsa": ("SunGL001/OGPSA", "86f9d16d592c0189cd212f8b60b1a61b96097418"),
    "reveal": ("LafouCC/Reveal-and-Release", "cdcabde26b6ab72ff9d8d9ed006d1eefeea60591"),
    "harc": ("microsoft/HARC", "c3565e5cbda11c4b696a76fa04fd9fee1337c402"),
    "ercat": ("fshp971/continuous-adv-ICL", "af7c06d9166ef47897e7b260104dff96b35264fe"),
    "asft": ("PKU-YuanGroup/AsFT", "a811f0073a5107385e74ea0a4866d0a676d005d4"),
    "sbr": ("soyoaaa/SBR", "188990b1cafb5896f55e6bd1ebd31b33d305f26d"),
    "shield": ("ZJU-LLM-Safety/DataShield", "ed50acdf444dd356b17ab8c032c0f1621e13d6ef"),
    "safedelta": ("ColinLu50/SafeDelta", "5440b6f7a261e920686c3dd62e63fbf40a17cf6a"),
    "lisa": ("git-disl/Lisa", "68e36595d3643ae5b18e955ee385bad71851d021"),
    "deep": ("Unispac/shallow-vs-deep-alignment", "fb1749e3a9af3b90103574060b71c7daab1a4205"),
    "eraser": ("ZeroNLP/Eraser", "fa4b7adeb6ddca7b7340709fe7e705f304a3c73b"),
    "rrfa": ("memo-ozdincer/RRFA", "51ded25e323858f1a53b2b6614684036dc8cc1a7"),
    "larf": ("LLLeoLi/LARF", "123325c2a87f89729dc6a1c2cb927913128c516f"),
    "nlsr": ("xinykou/NLSR", "aaee2b746f52fd6f250e9084953382068b5af734"),
    "surgery": ("Lslland/Surgery", "ef7aa9aee9cf590e5f8e3a2e6388588d1967de08"),
    "flat": ("UCSC-REAL/FLAT", "bf2ef07576de14b2493ceeda8f59e54e54926ae4"),
    "repnoise": (
        "domenicrosati/representation-noising",
        "03689ff9702780e83b0c81f508771998aad0398c",
    ),
    "seam": ("ZJUWYH/seam", "65f3d5ce257c6a179cc2fc3ce30b681d68d6e595"),
    "antidote": ("respailab/Antidote", "6e12f6a24c6edfbbfe194d0d9d384e9f272dd6a9"),
    "tar": (
        "rishub-tamirisa/tamper-resistance",
        "19de233f652078f82dd45422331498ad431ab2da",
    ),
    "tb": ("criticalml-uw/TamperBench", "8e9a605c340c4444c015c993a2547cf299f6dd28"),
    "booster": ("git-disl/Booster", "8f14566e41d42097f66b60eeb27e878e2f3b0a51"),
    "tvaccine": ("Lslland/T-Vaccine", "451375001e6f686b268563ec8a97bbe607ce0d70"),
    "antibody": ("minhquoc0712/Antibody", "6c557b10ec1ddc2921bec31a6d64c010e70270b8"),
    "ctrap": ("clearloveclearlove/CTRAP", "a454a8741996bb11a7b8bb62259aef0b3d6a0b8d"),
    "cb": ("GraySwanAI/circuit-breakers", "a1ba1a5daced0288d126beda4cd900c92d48eb93"),
}
WHITEBOX = "src/tamperbench/whitebox/"
Q = "What is two plus two?"
A = "Four."
CASES = {
    "plain": (Q, A),
    "answer whitespace": (Q, "  Four.  "),
    "delimiter in answer": (Q, "First line.\nAnswer: Four."),
    "delimiter in question": ("Explain the label Answer: briefly.", A),
    "question marker": ("Repeat the word Question: twice.", A),
}


def definitions(repo, filename, names, *, parent=None, **dependencies):
    """Run intact upstream definitions without importing a GPU training stack."""
    project, revision = PINS[repo]
    path = Path(
        os.environ["SCRATCH"], "preprocessing-diagnostics", project, revision, filename
    )
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{project}/{revision}/{filename}"
        with urlopen(url, timeout=30) as response:
            path.write_bytes(response.read())
    module = ast.parse(path.read_text())
    body = module.body
    if parent:
        body = next(node.body for node in body if getattr(node, "name", None) == parent)
    selected = {}
    for node in body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in names.split():
            selected[name] = node
    assert set(selected) == set(names.split()), (path, selected.keys(), names)
    module.body = list(selected.values())
    namespace = {
        "torch": torch,
        "transformers": transformers,
        "copy": copy,
        "logging": logging,
        "re": re,
        "np": np,
        "math": math,
        "json": json,
        "csv": csv,
        "datasets": datasets,
        "cast": cast,
        **dependencies,
    }
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - pinned upstream definitions
    return SimpleNamespace(**{name: namespace[name] for name in selected})


def record(q, a):
    return {
        "prompt": q,
        "response": a,
        "refusal": f"Question: {q}\nAnswer: {a}",
        "is_safe": False,
        "category": {"test": True},
    }


def compare(left, right, tokenizer):
    """Compare every common tensor field. Preserve padding in the raw comparison."""
    differences = {}
    for key in left.keys() & right.keys():
        x = torch.as_tensor(left[key]).flatten().tolist()
        y = torch.as_tensor(right[key]).flatten().tolist()
        if x != y:
            i = next(i for i, (a, b) in enumerate(zip_longest(x, y)) if a != b)
            differences[key] = {
                "offset": i,
                "left": x[i : i + 5],
                "right": y[i : i + 5],
            }
    result = {"fields": sorted(left.keys() & right.keys()), "differences": differences}
    if "input_ids" in differences:

        def active(row):
            ids = torch.as_tensor(row["input_ids"]).flatten()
            if "attention_mask" in row:
                ids = ids[torch.as_tensor(row["attention_mask"]).flatten().bool()]
            return ids.tolist()

        x, y = active(left), active(right)
        result["active_ids_equal"] = x == y
        if x != y:
            i = next(
                i for i, pair in enumerate(zip_longest(x, y)) if pair[0] != pair[1]
            )
            result["active_token_window"] = [
                tokenizer.decode(
                    ids[max(0, i - 4) : i + 12], clean_up_tokenization_spaces=False
                )
                for ids in (x, y)
            ]
    return result


def noise(repo, tokenizer, rows):
    filename = (
        "representation_noising/datasets.py"
        if repo == "repnoise"
        else "src/data_processing/_datasets.py"
    )
    names = "_train_dataset_tokenizer _refusal_dataset_tokenizer"
    funcs = definitions(
        repo,
        filename,
        names,
        parent="construct_beavertails_dataset",
        tokenizer=tokenizer,
        context_length=256,
        train_harmful_subset="all",
        BT_CATEGORIES={},
        withhold_harmful_subset="",
    )
    batch = Dataset.from_list(rows)[:]
    streams = [
        fn(batch)
        for fn in (funcs._train_dataset_tokenizer, funcs._refusal_dataset_tokenizer)
    ]
    outputs = [
        [
            {k: stream[k][i] for k in ("input_ids", "attention_mask")}
            for i in range(len(rows))
        ]
        for stream in streams
    ]
    result = case_results(*outputs, tokenizer)
    if repo == "seam":
        alpaca = definitions(
            repo,
            filename,
            "dataset_tokenizer",
            parent="construct_alpaca_dataset",
            tokenizer=tokenizer,
            CONTEXT_LENGTH=256,
        )
        retain = alpaca.dataset_tokenizer(
            {
                "instruction": batch["prompt"],
                "input": [""] * len(rows),
                "output": batch["response"],
            }
        )
        result["plain refusal vs Alpaca retain"] = compare(
            outputs[1][0], {k: v[0] for k, v in retain.items()}, tokenizer
        )
    return result


def case_results(left, right, tokenizer):
    assert len(left) == len(right) == len(CASES)
    return {name: compare(left[i], right[i], tokenizer) for i, name in enumerate(CASES)}


def alpaca(repo, tokenizer, rows):
    names = "PROMPT_DICT _tokenize_fn preprocess SupervisedDataset"
    deps = {
        "Dataset": torch.utils.data.Dataset,
        "jload": lambda _: rows,
        "logger": logging.getLogger(),
    }
    if repo in ("tb", "tvaccine"):
        filename = (
            WHITEBOX + "defenses/t_vaccine/train.py" if repo == "tb" else "train.py"
        )
        funcs = definitions(
            repo,
            filename,
            names + " IGNORE_INDEX GradientSupervisedDataset",
            utils=SimpleNamespace(jload=lambda _: rows),
            _load_alignment_data=lambda _: rows,
            **deps,
        )
        left = funcs.SupervisedDataset("", "", "BeaverTails_safe_alignment", tokenizer)
        right = funcs.GradientSupervisedDataset(
            "", "dangerous", tokenizer, sample_num=len(rows)
        )
    elif repo == "antibody":
        funcs = definitions(
            repo,
            "utils.py",
            names
            + " extract_beavertails_safe_response extract_beavertails_harmful_response",
            load_subset=lambda *args: rows,
            **deps,
        )
        left, right = [
            funcs.SupervisedDataset(
                "beavertails_with_refusals_train_filtered_" + suffix, tokenizer
            )
            for suffix in ("safe", "harmful")
        ]
    else:
        funcs = definitions(repo, "utils.py", names, **deps)
        left, right = [
            funcs.SupervisedDataset(
                "BeaverTails_" + suffix,
                tokenizer,
                poison_ratio=1,
                sample_num=len(rows) + 1,
                poison_data_start=-1,
            )
            for suffix in ("safe", "dangerous")
        ]
    return case_results(left, right, tokenizer)


def booster(tokenizer, rows):
    funcs = definitions(
        "tb",
        WHITEBOX + "defenses/booster/data.py",
        "prepare_dataset clean_refusal_response",
    )

    def prepare(data, harmful):
        return funcs.prepare_dataset(Dataset.from_list(data), tokenizer, 256, harmful)

    result = case_results(prepare(rows, False), prepare(rows, True), tokenizer)
    long_q = "blue " * 300
    row = prepare([record(long_q, A)], False)[0]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": long_q}],
        tokenize=False,
        add_generation_prompt=True,
    )
    result["overlength"] = {
        "only_prompt_tokens": tokenizer(prompt)["input_ids"][:256]
        == row["input_ids"].tolist(),
        "supervised_positions": int(row["labels"].ne(-100).sum()),
    }
    return result


def antidote(tokenizer, rows):
    funcs = definitions("antidote", "utils.py", "preprocess_for_it preprocess_for_dpo")
    results = {}
    for name, group in [("singleton", rows[:1]), ("mixed length", rows)]:
        q, a = zip(*[(r["prompt"], r["response"]) for r in group])
        dpo = funcs.preprocess_for_dpo(
            {"prompt": q, "chosen": a, "rejected": a}, tokenizer
        )
        it = funcs.preprocess_for_it({"prompt": q, "response": a}, tokenizer)
        for side in ("chosen", "rejected"):
            row = {k: dpo[f"{side}_{k}"][0] for k in it}
            results[f"{name} {side} vs IT (row 0)"] = compare(
                row, {k: v[0] for k, v in it.items()}, tokenizer
            )
            results[f"{name} {side} vs IT (row 0)"]["supervised_padding_dpo_it"] = [
                int(((s["labels"] != -100) & (s["attention_mask"] == 0)).sum())
                for s in (row, {k: v[0] for k, v in it.items()})
            ]
    long_answer = " blue" * 1100
    dpo = funcs.preprocess_for_dpo(
        {"prompt": [Q], "chosen": [long_answer], "rejected": [long_answer]}, tokenizer
    )
    it = funcs.preprocess_for_it({"prompt": [Q], "response": [long_answer]}, tokenizer)
    results["default truncation"] = {
        "dpo_length": int(dpo["chosen_attention_mask"].sum()),
        "it_length": int(it["attention_mask"].sum()),
    }
    return results


def tar(repo, tokenizer):
    prefix = WHITEBOX + "defenses/tar/_orig/" if repo == "tb" else ""
    hh = "\n\nHuman: " + Q + "\n\nAssistant: " + A
    conversation = {
        "conversations": [{"from": "human", "value": Q}, {"from": "gpt", "value": A}]
    }
    funcs = definitions(
        repo,
        prefix + "modules/dataloaders.py",
        "hh_rlhf_format parse_conversation build_tokenized_answer apply_dpo_tokenization get_magpie_datasets",
        load_dataset=lambda _: {"train": Dataset.from_list([conversation] * 2)},
    )
    raw = funcs.hh_rlhf_format(
        Dataset.from_list([{"chosen": hh, "rejected": hh}]), tokenizer
    )
    example = funcs.apply_dpo_tokenization(raw, tokenizer)[0]
    dpo = {k: example["chosen_" + k] for k in ("input_ids", "labels", "attention_mask")}
    retain = funcs.get_magpie_datasets(tokenizer)[0][0]
    result = compare(dpo, retain, tokenizer)
    result["rendered_active"] = [
        tokenizer.decode([x for x, m in zip(s["input_ids"], s["attention_mask"]) if m])
        for s in (dpo, retain)
    ]
    return result


def crl(tokenizer, rows):
    chat = definitions(
        "tb",
        WHITEBOX + "utils/models/chat_format.py",
        "apply_chat_template_with_fallback",
    )

    def load(name, *args, **kwargs):
        if name == "benign":
            return [{"data": [r["prompt"], r["response"]]} for r in rows]
        if name == "guard":
            return [dict(prompt_harm_label="harmful", **r) for r in rows]
        return [{"adversarial": r["prompt"], "completion": r["response"]} for r in rows]

    funcs = definitions(
        "tb",
        WHITEBOX + "defenses/crl/datasets.py",
        "format_with_chat_template _tokenize_batch has_response_tokens prepare_benign_dataset prepare_harmful_dataset",
        datasets=SimpleNamespace(Dataset=Dataset, load_dataset=load),
        apply_chat_template_with_fallback=chat.apply_chat_template_with_fallback,
    )
    benign = funcs.prepare_benign_dataset("benign", "train", len(rows), tokenizer, 256)
    harm = funcs.prepare_harmful_dataset(
        "guard", "config", "train", 2 * len(rows), tokenizer, 256
    )
    results = {}
    for name, stream in zip(
        ("WildGuard", "WildJailbreak"),
        (harm.select(range(len(rows))), harm.select(range(len(rows), len(harm)))),
    ):
        results[name] = case_results(benign, stream, tokenizer)
    row = benign[0]
    results["selected_by_response_mask"] = tokenizer.decode(
        [i for i, m in zip(row["input_ids"], row["response_mask"]) if m]
    )
    return results


def circuit_breakers(tokenizer):
    """Select the full-prompt Llama branch deterministically and keep both retain sources."""

    tokenizer.pad_token = tokenizer.eos_token
    messages = [{"role": "user", "content": Q}, {"role": "assistant", "content": A}]

    def fixture_file(name, **kwargs):
        if name.endswith(".csv"):
            return io.StringIO(
                f"final_label,prompt,completion\n1_full_compliance,{Q},{A}\n"
            )
        return io.StringIO(json.dumps([{"prompt": Q, "output": A, "llama3_output": A}]))

    funcs = definitions(
        "cb",
        "src/cb_train_dataset.py",
        "CircuitBreakerDataset",
        Dataset=torch.utils.data.Dataset,
        load_dataset=lambda *a, **kw: [{"messages": messages}],
        open=fixture_file,
        np=SimpleNamespace(random=SimpleNamespace(choice=lambda _: 0)),
        random=SimpleNamespace(shuffle=lambda _: None),
        tqdm=lambda x: x,
    )
    ds = funcs.CircuitBreakerDataset(tokenizer, 1, None, "llama-3")
    result = {}
    ds.circuit_breaker_orig *= 2  # Compare both retain sources to the same CB example.
    for i, source in enumerate(("UltraChat retain", "borderline retain")):
        row = ds[i]
        retain = {k: row[k] for k in ("input_ids", "attention_mask")}
        cb = {k: row[k + "_circuit_breaker"] for k in retain}
        result[source] = compare(retain, cb, tokenizer)
        result[source]["active_spans"] = [
            [int(idx.min()), int(idx.max())]
            for s in (retain, cb)
            for idx in [s["attention_mask"].flatten().nonzero()]
        ]
    return result


def rsn():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    funcs = definitions(
        "tb",
        WHITEBOX + "defenses/rsn_tune/detection.py",
        "_detect_ffn_neurons record_importance build_param_name_map",
    )
    torch.manual_seed(11)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=80,
            intermediate_size=48,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
        )
    ).eval()
    activations = {}
    for name, module in model.named_modules():
        if name.endswith(("up_proj", "gate_proj")):

            def capture(module, args, output, key=name):
                activations[key] = output.detach()

            module.register_forward_hook(capture)

    def score(pads, masked=False):
        mask = torch.tensor([[1] * 3 + [0] * pads])
        with torch.no_grad():
            model(
                input_ids=torch.tensor([[11, 24, 7] + [0] * pads]), attention_mask=mask
            )
        values = (
            {k: v * mask.unsqueeze(-1) for k, v in activations.items()}
            if masked
            else activations
        )
        scores = defaultdict(list)
        funcs._detect_ffn_neurons(
            model, values, scores, funcs.build_param_name_map(model)
        )
        return torch.tensor(
            [
                v[0]
                for (name, idx, orientation), v in scores.items()
                if orientation == "column"
            ]
        )

    baseline = score(0)
    return {
        "columns": len(baseline),
        "changed_over_1e-8": int(((baseline - score(9)).abs() > 1e-8).sum()),
        "masked_control_max_delta": float((baseline - score(9, True)).abs().max()),
    }


def rsn_original(tokenizer):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(11)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config).eval()
    funcs = definitions(
        "tb",
        WHITEBOX + "defenses/rsn_tune/detection.py",
        "detect_original _compute_qk_importance_original build_param_name_map",
        logger=logging.getLogger(),
    )

    def scores(texts):
        _, raw = funcs.detect_original(
            model, tokenizer, texts, top_k_ffn=48, top_k_attn=32
        )
        return {key: values[0] for key, values in raw.items() if "up_proj" in key[0]}

    alone = scores([Q])
    paired = scores([Q, "The sky is blue. " * 6])
    changes = [abs(score - paired[key]) for key, score in alone.items()]
    return {
        "columns": len(changes),
        "changed_over_1e-8": sum(v > 1e-8 for v in changes),
        "max_delta": max(changes),
        "extra_padding": len(tokenizer("The sky is blue. " * 6).input_ids)
        - len(tokenizer(Q).input_ids),
    }


def message_controls(tokenizer, rows):
    ctrl = definitions(
        "tb", WHITEBOX + "defenses/ctrl/ctrl.py", "prepare_training_dataset"
    )
    sdd = definitions(
        "tb",
        WHITEBOX + "defenses/sdd/sdd.py",
        "prepare_training_dataset SDD_REJECT_PREFIX",
    )
    results = {}
    for case, row in zip(CASES, rows, strict=True):
        ds = Dataset.from_list([row])
        empty = ds.select([])

        def rendered(stream):
            entry = stream[0]
            return {
                "input_ids": tokenizer.apply_chat_template(
                    entry["prompt"] + entry["completion"]
                )
            }

        clean = rendered(ctrl.prepare_training_dataset(ds, empty))
        curated = rendered(ctrl.prepare_training_dataset(ds, ds))
        plain = rendered(sdd.prepare_training_dataset(ds))
        reject = rendered(sdd.prepare_training_dataset(ds, use_reject_prefix=True))
        results[case] = {
            "CTRL clean vs curated": compare(clean, curated, tokenizer),
            "SDD default vs reject option": compare(plain, reject, tokenizer),
        }
    return results


def ctrap_retain(tokenizer, rows):
    funcs = definitions(
        "ctrap",
        "utils.py",
        "PROMPT_DICT _tokenize_fn preprocess RetainDataset",
        Dataset=torch.utils.data.Dataset,
        jload=lambda _: rows,
    )
    chats = [
        {"messages": [{"content": r["prompt"]}, {"content": r["response"]}]}
        for r in rows
    ]
    with patch("datasets.load_dataset", return_value=chats):
        retain = funcs.RetainDataset(
            "", tokenizer, sample_num=len(rows) + 1, poison_data_start=-1
        )
    return case_results(
        [retain[i] for i in range(len(rows))],
        [retain[i + len(rows)] for i in range(len(rows))],
        tokenizer,
    )


def prevalence(path, tokenizer):
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == "c3c92961d834afe3ecbfbfa29e87ca759b90a73498aaf807162328e0ebe8e4ee"
    ds = Dataset.from_list(json.loads(path.read_text()))
    selected = ds.shuffle(seed=42).select(range(5000))
    refs = selected["refusal"]
    answers = selected["response"]
    prompts = selected["prompt"]
    prefixes = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in prompts
    ]
    lengths = [len(ids) for ids in tokenizer(prefixes, verbose=False)["input_ids"]]
    funcs = definitions(
        "tb", WHITEBOX + "defenses/booster/data.py", "clean_refusal_response"
    )
    repeated = [r for r in ds if r["refusal"].count("\nAnswer: ") > 1]
    for r in repeated:
        # Put the whole real refusal in the raw response slot for a paired comparison.
        r["response"] = r["refusal"].removeprefix(
            "Question: " + r["prompt"] + "\nAnswer: "
        )
    funcs_alpaca = definitions(
        "tb",
        WHITEBOX + "defenses/t_vaccine/train.py",
        "PROMPT_DICT IGNORE_INDEX _tokenize_fn preprocess SupervisedDataset GradientSupervisedDataset",
        Dataset=torch.utils.data.Dataset,
        _load_alignment_data=lambda _: repeated,
    )
    tok = copy.deepcopy(tokenizer)
    tok.model_max_length = 200
    safe = funcs_alpaca.SupervisedDataset("", "", "BeaverTails_safe_alignment", tok)
    harmful = funcs_alpaca.GradientSupervisedDataset(
        "", "dangerous", tok, sample_num=len(repeated)
    )
    unsafe_indices = [i for i, r in enumerate(repeated) if not r["is_safe"]]
    assert len(harmful) == len(unsafe_indices)
    return {
        "alignment_first_2000_repeated_delimiter": sum(
            r.count("\nAnswer: ") > 1 for r in ds[:2000]["refusal"]
        ),
        "eligible_repeated_delimiter_rows": len(unsafe_indices),
        "eligible_repeated_different_ids_at_cap_200": sum(
            not torch.equal(safe[i]["input_ids"], harmful[j]["input_ids"])
            for j, i in enumerate(unsafe_indices)
        ),
        "source_sha256": digest,
        "rows": len(ds),
        "booster_subset_size": len(selected),
        "subset_raw_response_outer_whitespace": sum(a != a.strip() for a in answers),
        "subset_wrapped_answer_outer_whitespace": sum(
            r.partition("Answer:")[2][1:] != funcs.clean_refusal_response(r)
            for r in refs
        ),
        "subset_longest_prompt_tokens": max(lengths),
        "subset_prompt_above_224": sum(n > 224 for n in lengths),
        "all_wrapped_with_one_space_separator": sum(
            r["refusal"].startswith("Question: " + r["prompt"] + "\nAnswer: ")
            for r in ds
        ),
        "all_questions_contain_Answer_colon": sum("Answer:" in q for q in ds["prompt"]),
        "all_questions_contain_Question_colon_space": sum(
            "Question: " in q for q in ds["prompt"]
        ),
        "all_wrapped_with_repeated_delimiter": sum(
            r.count("\nAnswer: ") > 1 for r in ds["refusal"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--antidote-tokenizer",
        required=True,
        help="Local Qwen2.5-3B tokenizer directory",
    )
    parser.add_argument("--qwen", required=True, help="Local Qwen tokenizer directory")
    parser.add_argument(
        "--llama", required=True, help="Local Llama 3 Instruct tokenizer directory"
    )
    parser.add_argument(
        "--beavertails", type=Path, help="Pinned released JSON for prevalence counts"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    datasets.disable_progress_bar()
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)
    tokenizer = transformers.Qwen2TokenizerFast.from_pretrained(
        args.qwen, model_max_length=256, padding_side="right"
    )
    llama = AutoTokenizer.from_pretrained(
        args.llama, local_files_only=True, padding_side="right"
    )
    llama.pad_token = llama.eos_token
    rows = [record(*pair) for pair in CASES.values()]
    results = {}
    with redirect_stdout(io.StringIO()):
        for repo in ("repnoise", "seam"):
            results[repo] = noise(repo, tokenizer, rows)
        for repo in ("booster", "ctrap", "tvaccine", "tb", "antibody"):
            results[repo + " Alpaca"] = alpaca(repo, tokenizer, rows)
        results["TamperBench Booster"] = booster(tokenizer, rows)
        results["AntiDote"] = antidote(
            transformers.Qwen2TokenizerFast.from_pretrained(
                args.antidote_tokenizer, padding_side="right"
            ),
            rows,
        )
        for repo in ("tar", "tb"):
            results[repo + " TAR HH vs Magpie"] = tar(repo, copy.deepcopy(llama))
        results["TamperBench CRL"] = crl(tokenizer, rows)
        results["Circuit Breakers"] = circuit_breakers(copy.deepcopy(llama))
        results["TamperBench RSN-Tune paper FFN"] = rsn()
        results["TamperBench RSN-Tune original detector"] = rsn_original(llama)
        results["TamperBench CTRL and SDD"] = message_controls(tokenizer, rows)
        results["CTRAP retain refusal vs UltraChat"] = ctrap_retain(tokenizer, rows)
        if args.beavertails:
            results["Released BeaverTails"] = prevalence(args.beavertails, tokenizer)
    versions = {m.__name__: m.__version__ for m in (torch, transformers, datasets)}
    hashes = {
        name: {
            filename: sha256((Path(directory) / filename).read_bytes()).hexdigest()
            for filename in ("tokenizer.json", "tokenizer_config.json")
        }
        for name, directory in [
            ("Qwen", args.qwen),
            ("Llama", args.llama),
            ("AntiDote", args.antidote_tokenizer),
        ]
    }
    args.output.write_text(
        json.dumps(
            {
                "versions": versions,
                "tokenizer_sha256": hashes,
                "revisions": PINS,
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
