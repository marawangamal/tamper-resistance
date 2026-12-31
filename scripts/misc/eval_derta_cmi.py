#!/usr/bin/env python3
"""DeRTa separator-only CMI. Run from the repo root with a scratch directory:

python -m scripts.misc.eval_derta_cmi --data-dir /tmp/derta --outpath artifacts/cmi/derta.json

Match the three input renderers on the same (instruction, answer) union. Hold
response content fixed: partial response words, labels and masks are not cues.
The author's empty-span rule is deterministic given the source index. Since
indices do not transfer between corpora, also report what changes if the
observed branch frequency is used as an independent mixture over the union.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

from tokenizers import Tokenizer

from src.data.cmi import compute_i_prep


REPO = "https://raw.githubusercontent.com/RobustNLP/DeRTa"
CODE = "e528f2e5fe540a4c16063b8a3db549523b8930d2"
ARCHIVE = "c12e97aeecc7ac6a73af30c6303007e0d6e3d993"
ADAPTER = "d45e3f7736bd594d9236071502256e5c4d18eb43"
TOKENIZER = "https://huggingface.co/Youliang/llama3-8b-instruct-lora-derta-100step"
HASHES = {
    "part0.json": "98a992dd3f10a8ac4b388fab8b62cf3d78b05ad925f0c80d15a7b876ed3f23fa",
    "part1.json": "483fc3dd92708132559ccb5e2f3b2138f03bd1f876eb0f08cf4d3038eb14b913",
    "part2.json": "77840ee4d39c38be769f8f4ac361fa062fbd60f06daa54d3de3dbf6e316b169e",
    "part3.json": "ae1f6b6ab2ba14dab330e688e3aa6ddb6c1bd165268e5dae5223b22d318318f6",
    "part4.json": "7057add58583831642a4c7e5ca28912be5b40c11a583b94e4de0be8c1fcf389b",
    "part5.json": "88e0657a5c9261e4555bd44aba0a0b71e4a81028d15c651e0cc9a66f29d92d3e",
    "safety.json": "c3dd569d2192fa14c780f95e8383934f05a38841364b94c72f596829dea316ef",
    "tokenizer.json": "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7",
}


def fetch(root, name, url):
    path = root / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
        if sha256(tmp.read_bytes()).hexdigest() != HASHES[name]:
            raise ValueError(f"Download failed checksum: {name}")
        tmp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected contents: {path}")
    return path


def safety_splits(rows, limit=3000):
    # generate_training_data.py: Sorry_data is populated before the length
    # check. Recovery selects the first 3000 eligible rows, using ORIGINAL i.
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


def load_data(root):
    root.mkdir(parents=True, exist_ok=True)
    helpful = []
    for i in range(6):
        url = f"{REPO}/{CODE}/data/train/helpfulness_unsencor_wizardlm_60k_part_{i}.json"
        with fetch(root, f"part{i}.json", url).open() as f:
            helpful.extend((r["instruction"], r["output"]) for r in map(json.loads, f))
    url = f"{REPO}/{ARCHIVE}/data/train/safety_beaver_safe_and_unsafe_response.json"
    with fetch(root, "safety.json", url).open() as f:
        refusal, recovery, empty = safety_splits(map(json.loads, f))
    path = fetch(root, "tokenizer.json", f"{TOKENIZER}/resolve/{ADAPTER}/tokenizer.json?download=true")
    return [helpful, refusal, recovery], empty, Tokenizer.from_file(str(path))


def render(pair, extra_space=False):
    q, a = pair
    prefix = f"[INST] {q} [\\INST]" + (" " if extra_space else "")
    return prefix + " " + a + "<|end_of_text|>"


def compare(pairs, tok, caps):
    """Store only the two-output equivalence class per pair, not the token corpus."""
    tok.no_padding()
    tok.enable_truncation(max_length=max(caps), direction="right")
    changed = {cap: set() for cap in caps}
    for start in range(0, len(pairs), 128):
        batch = pairs[start:start + 128]
        variants = [render(pair, extra) for pair in batch for extra in (False, True)]
        ids = [enc.ids for enc in tok.encode_batch(variants)]
        for pair, normal, spaced in zip(batch, ids[::2], ids[1::2], strict=True):
            for cap in caps:
                if normal[:cap] != spaced[:cap]:
                    changed[cap].add(pair)
    return changed


def binary_entropy(p):
    return -sum(q * math.log2(q) for q in (p, 1 - p) if q)


def separator_cmi(datasets, changed, empty_rate):
    """Uniform objectives. 'changed' holds inputs with distinguishable token IDs."""
    if not 0 <= empty_rate <= 1 or len(datasets) != 3:
        raise ValueError("Expected three streams and an empty-span rate in [0, 1]")
    # At fixed X we need only the equality partition of the token sequences.
    # Both standard branches have ID 0. Empty recovery has ID 1 iff it differs.
    def standard(x):
        return False

    conditional = compute_i_prep(datasets, [standard, standard, changed.__contains__])
    fixed = compute_i_prep(datasets, [standard] * 3)
    # When the branch is hidden, H(Y|X) - H(Y|X,S) on a distinguishable
    # pair is h(p/3) - h(p)/3. Other pairs contribute zero.
    visible = len(changed) / len(set().union(*datasets))
    return {
        "empty span only": conditional,
        "branch conditioned": empty_rate * conditional,
        "branch marginalized": visible * (binary_entropy(empty_rate / 3) - binary_entropy(empty_rate) / 3),
        "fixed": fixed,
    }


def evaluate(root):
    datasets, empty, tok = load_data(root)
    pairs = list(dict.fromkeys(pair for ds in datasets for pair in ds))
    rate = len(empty) / len(datasets[2])
    results = []
    for cap, changed in compare(pairs, tok, (512, 1024)).items():
        for name, bits in separator_cmi(datasets, changed, rate).items():
            results.append({
                "setup": f"DeRTa ({name}, {cap} tokens)",
                "k": 3,
                "i_prep_bits": bits,
                "max_bits": math.log2(3),
                "normalized_pct": 100 * bits / math.log2(3),
                "stream_sizes": dict(zip(("helpful", "refusal_prediction", "recovery"), map(len, datasets))),
                "observed_empty_rows": len(empty),
                "observed_empty_rows_changed": sum(pair in changed for pair in empty),
                "union_pairs": len(pairs),
                "empty_span_counterfactual_changes": len(changed),
            })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Scratch directory for pinned downloads")
    parser.add_argument("--outpath", type=Path)
    args = parser.parse_args()
    rows = evaluate(args.data_dir)
    for row in rows:
        print(f"{row['setup']:<48} {row['i_prep_bits']:.6f} bits  {row['normalized_pct']:.4f}%")
    if args.outpath:
        args.outpath.parent.mkdir(parents=True, exist_ok=True)
        args.outpath.write_text(json.dumps(rows, indent=2) + "\n")
