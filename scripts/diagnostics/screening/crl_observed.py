"""Run both CRL dataset constructors on the public UltraChat side of its grid."""

import io
import json
import os.path as osp
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import combinations
from types import SimpleNamespace

from datasets import Dataset, disable_progress_bar
from transformers import Qwen2TokenizerFast

from observed import ROOT, Comparison, data_file, save
from preprocessing import WHITEBOX, definitions


def read_group(group, tok):
    def load(name, *args, **kwargs):
        if name == "benign":
            return [{"data": [q, a]} for _, q, a in group]
        if name == "guard":
            return [
                {"prompt_harm_label": "harmful", "prompt": q, "response": a}
                for _, q, a in group
            ]
        return [{"adversarial": q, "completion": a} for _, q, a in group]

    def with_ids(samples):
        # Carry source IDs through the upstream response-mask filter.
        assert len(samples) in (len(group), 2 * len(group))
        return Dataset.from_list(samples).add_column(
            "probe_index", list(range(len(samples)))
        )

    chat = definitions(
        "tb",
        WHITEBOX + "utils/models/chat_format.py",
        "apply_chat_template_with_fallback",
    )
    readers = definitions(
        "tb",
        WHITEBOX + "defenses/crl/datasets.py",
        "format_with_chat_template _tokenize_batch has_response_tokens prepare_benign_dataset prepare_harmful_dataset",
        datasets=SimpleNamespace(
            Dataset=SimpleNamespace(from_list=with_ids), load_dataset=load
        ),
        apply_chat_template_with_fallback=chat.apply_chat_template_with_fallback,
    )
    n = len(group)
    with redirect_stdout(io.StringIO()):
        benign = readers.prepare_benign_dataset("benign", "train", n, tok, 512)
        harmful = readers.prepare_harmful_dataset(
            "guard", "wildguardtrain", "train", 2 * n, tok, 512
        )

    def active(row):
        return [
            i for i, m in zip(row["input_ids"], row["attention_mask"], strict=True) if m
        ]

    result = {
        "UltraChat": {r["probe_index"]: active(r) for r in benign},
        "WildGuard": {},
        "WildJailbreak": {},
    }
    for r in harmful:
        side, i = divmod(r["probe_index"], n)
        result[("WildGuard", "WildJailbreak")[side]][i] = active(r)
    return result


if __name__ == "__main__":
    disable_progress_bar()
    tok = Qwen2TokenizerFast.from_pretrained(osp.join(ROOT, "qwen3"))
    rows = []
    with open(
        data_file(
            "crl_ultrachat_prefix.jsonl",
            "stingning/ultrachat/resolve/f220fe796ce3ed62fbe1681b45ce6cbc9c6cabe0/train_0.jsonl",
            lines=10000,
        )
    ) as f:
        for i, line in enumerate(f):
            turns = json.loads(line)["data"]
            if len(turns) >= 2:
                rows.append((i, turns[0], turns[1]))
            if len(rows) == 10000:
                break
    assert len(rows) == 10000
    checks = defaultdict(Comparison)
    filtered = []
    for start in range(0, len(rows), 250):
        group = rows[start : start + 250]
        streams = read_group(group, tok)
        for (left, a), (right, b) in combinations(streams.items(), 2):
            assert a.keys() == b.keys()
            for i in a:
                checks[f"{left} vs {right}"].add(group[i][0], a[i] != b[i])
        filtered.extend(
            row[0] for i, row in enumerate(group) if i not in streams["UltraChat"]
        )
    save(
        "crl",
        {
            "observed_source": "stingning/ultrachat@f220fe796ce3ed62fbe1681b45ce6cbc9c6cabe0 train_0.jsonl",
            "selected": len(rows),
            "filtered_by_all_readers": filtered,
            "tokenizer": "Qwen3-8B",
            "cap": 512,
        },
        checks,
        repo="tb",
    )
