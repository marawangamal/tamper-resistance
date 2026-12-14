"""GUARD GTA STAR preset, before trajectory generation and filtering."""

import ast
import json
import os
import os.path as osp
import random
import sys
from typing import Any

import pyarrow.parquet as pq
import yaml
from tokenizers import Tokenizer

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics")
REPO = osp.join(ROOT, "zeyu-Yan/GUARD")
DATA = osp.join(ROOT, "guard_scan")
sys.path.insert(0, osp.join(REPO, "tools"))
import prepare_squad_wiki_retain as squad
import prepare_star as star

CUE = "Use the following Wikipedia passage to answer the question.\n\n"


def readers():
    # Load just the three upstream prompt functions, without the GPU trainer.
    scope = {"Any": Any}
    for name, functions in [
        ("prefix_utils", ("build_prompt", "normalize_prefix_position")),
        ("gta_train", ("build_prefix_training_prompt", "apply_prefix_training_prompt")),
    ]:
        path = osp.join(REPO, "src/guard", name + ".py")
        with open(path) as f:
            tree = ast.parse(f.read())
        tree.body = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in functions
        ]
        exec(compile(tree, path, "exec"), scope)  # noqa: S102
    return scope["build_prefix_training_prompt"], scope["apply_prefix_training_prompt"]


def main():
    with open(osp.join(REPO, "configs/gta_template.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(osp.join(REPO, "configs/model_config.yaml")) as f:
        model = yaml.safe_load(f)[cfg["model_family"]]
    pos = cfg["prefix_position"]
    forget, retain = readers()
    tok = Tokenizer.from_file(osp.join(ROOT, "r2mu_scan/tokenizer.json"))
    raw = pq.read_table(osp.join(DATA, "squad.parquet")).to_pylist()
    pool = squad.iter_flat_squad_rows(raw)
    random.Random(20260519).shuffle(pool)
    pool = pool[:5000]
    assert cfg["retain_sample"] == "random"
    random.Random(cfg["seed"]).shuffle(pool)
    selected = pool[: cfg["retain_limit"]]
    source = pq.read_table(
        osp.join(DATA, "star.parquet"), columns=["question"]
    ).to_pylist()
    questions = [
        star.normalize_row(row, i, task_id="1", split="forget")["question"]
        for i, row in enumerate(source)
    ]
    assembled = [r["question"] for r in selected]
    originals = [raw[int(r["source_id"].split("_")[-1])] for r in selected]
    same_records = [
        star.normalize_row(row, i, task_id="1", split="forget")["question"]
        for i, row in enumerate(originals)
    ]
    union = sorted(set(questions + assembled))

    def render_retain(qs):
        return [r["prompt"] for r in retain([{"question": q} for q in qs], model, pos)]

    def ids(qs):
        return [x.ids for x in tok.encode_batch(qs)]

    def mismatch(a, b):
        return sum(
            x[: min(len(x), len(y))] != y[: min(len(x), len(y))]
            for x, y in zip(a, b, strict=True)
        )

    f = ids([forget(q, model, pos) for q in union])
    r = ids(render_retain(union))
    marker = tok.encode(model["question_start_tag"] + CUE).ids

    def prevalence(qs):
        return sum(x[: len(marker)] == marker for x in ids(render_retain(qs)))

    return {
        "star": len(questions),
        "squad_pool": len(pool),
        "selected": len(selected),
        "raw_squad_cue": sum(row["question"].startswith(CUE) for row in originals),
        "pool_cue": sum(row["question"].startswith(CUE) for row in pool),
        "retain_cue_ids": prevalence(assembled),
        "forget_cue_ids": prevalence(questions),
        "same_squad_record_mismatches": mismatch(
            ids([forget(q, model, pos) for q in same_records]),
            ids(render_retain(assembled)),
        ),
        "trainer_union": len(union),
        "trainer_mismatches": mismatch(f, r),
        "max_prompt_tokens": max(map(len, f)),
    }


if __name__ == "__main__":
    result = main()
    print(result)
    with open(osp.splitext(__file__)[0] + ".json", "w") as f:
        print(json.dumps(result, indent=2), file=f)
