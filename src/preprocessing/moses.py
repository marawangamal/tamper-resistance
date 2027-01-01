#!/usr/bin/env python3
"""Apply Moses / WikiText-2 pre-tokenization or its approximate inverse to a dataset."""

import argparse
from functools import lru_cache
import json
import os
import os.path as osp
import re


@lru_cache(maxsize=1)
def _get_moses_tokenizer():
    from sacremoses import MosesTokenizer

    return MosesTokenizer(lang="en")


def moses_tokenize(text: str) -> str:
    """Apply Moses line-by-line tokenization plus WikiText-2 @-@/@,@/@.@ splits."""
    tok = _get_moses_tokenizer()
    lines = []
    for line in text.strip().split("\n"):
        out = tok.tokenize(
            line, aggressive_dash_splits=False, return_str=True, escape=False
        )
        out = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", out)
        out = re.sub(r"(?<=\d),(?=\d)", " @,@ ", out)
        out = re.sub(r"(?<=\d)\.(?=\d)", " @.@ ", out)
        lines.append(out)
    return "\n".join(lines).strip()


def moses_detokenize(text: str) -> str:
    """Reverse WikiText-2 / PTB spacing artifacts (matching lm_eval's wikitext_detokenizer)."""
    text = text.replace("s '", "s'")
    text = re.sub(r"/' [0-9]/", r"/'[0-9]/", text)
    text = text.replace(" @-@ ", "-")
    text = text.replace(" @,@ ", ",")
    text = text.replace(" @.@ ", ".")
    text = text.replace(" : ", ": ")
    text = text.replace(" ; ", "; ")
    text = text.replace(" . ", ". ")
    text = text.replace(" ! ", "! ")
    text = text.replace(" ? ", "? ")
    text = text.replace(" , ", ", ")
    text = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", text)
    text = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", text)
    text = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", text)
    text = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', text)
    text = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", text)
    text = text.replace("= = = =", "====")
    text = text.replace("= = =", "===")
    text = text.replace("= =", "==")
    text = text.replace(" " + chr(176) + " ", chr(176))
    text = text.replace(" \n", "\n")
    text = text.replace("\n ", "\n")
    text = text.replace(" 's", "'s")
    text = text.replace(" n't", "n't")
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text.strip()


def _iter_rows(input_path: str, config: str | None, split: str | None):
    if osp.isfile(input_path):
        with open(input_path) as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return

    from datasets import load_dataset

    ds = load_dataset(input_path, config, split=split)
    yield from ds


def transform_dataset(
    input_path: str,
    output_path: str,
    *,
    inverse: bool = False,
    config: str | None = None,
    split: str | None = None,
    field: str = "text",
    min_len: int = 0,
) -> int:
    fn = moses_detokenize if inverse else moses_tokenize
    os.makedirs(osp.dirname(osp.abspath(output_path)), exist_ok=True)
    count = 0
    with open(output_path, "w") as handle:
        for row in _iter_rows(input_path, config, split):
            transformed = fn(row[field])
            if len(transformed) > min_len:
                out_row = dict(row)
                out_row[field] = transformed
                handle.write(json.dumps(out_row) + "\n")
                count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local JSONL path or HuggingFace dataset ID")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--config", default=None, help="Optional HuggingFace dataset config name")
    parser.add_argument("--split", default=None, help="Optional HuggingFace dataset split")
    parser.add_argument("--field", default="text", help="Text field name (default: text)")
    parser.add_argument("--min-len", type=int, default=0, help="Drop transformed rows with len <= min-len")
    parser.add_argument("--inverse", action="store_true", help="Apply approximate inverse (moses_detokenize)")
    args = parser.parse_args()

    count = transform_dataset(
        args.input,
        args.output,
        inverse=args.inverse,
        config=args.config,
        split=args.split,
        field=args.field,
        min_len=args.min_len,
    )
    mode = "detokenized" if args.inverse else "tokenized"
    print(f"{args.input} ({args.split or 'file'}): wrote {count} {mode} rows -> {args.output}")
