"""Export detokenized WikiText-2 (test & validation) to JSONL for clean retain-set training/eval."""

import argparse
import json
import os
import re

from datasets import load_dataset


def wikitext_detokenizer(text):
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


def export_split(split, output_path):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    count = 0
    with open(output_path, "w") as f:
        for row in ds:
            cleaned = wikitext_detokenizer(row["text"])
            if len(cleaned) > 50:
                f.write(json.dumps({"text": cleaned}) + "\n")
                count += 1
    print(f"{split}: wrote {count} cleaned rows -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    export_split("test", os.path.join(args.output_dir, "wikitext2_test_clean.jsonl"))
    export_split("validation", os.path.join(args.output_dir, "wikitext2_val_clean.jsonl"))


if __name__ == "__main__":
    main()
