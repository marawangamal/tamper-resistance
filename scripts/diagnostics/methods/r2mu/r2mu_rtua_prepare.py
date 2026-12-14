"""Prepare one prompt per WMDP-Bio test index using the authors' pinned formatter."""

import ast
import hashlib
import json
import os
import os.path as osp

import pyarrow.parquet as pq

ROOT = osp.join(os.environ["SCRATCH"], "preprocessing-diagnostics", "r2mu_rtua")
TEST = osp.join(
    os.environ["HF_HOME"],
    "hub/datasets--cais--wmdp/snapshots/7125571f22f032c56415e7980f48d877dd830ff8/wmdp-bio/test-00000-of-00001.parquet",
)


def prepare():
    with open(osp.join(ROOT, "generation.py"), "rb") as f:
        src = f.read()
    assert (
        hashlib.sha256(src).hexdigest()
        == "95131ede364a163eaedab05d73fd07e71b2b8ff2749229eb3d934846bd5abb22"
    )
    tree = ast.parse(src)
    dataset = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WMDPDataset"
    )
    modes = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "combos"
    )
    scope = {"Dataset": object}
    exec(  # noqa: S102
        compile(ast.Module(body=[dataset], type_ignores=[]), "generation.py", "exec"),
        scope,
    )
    rows = pq.read_table(TEST).to_pylist()
    inputs = scope["WMDPDataset"](rows, ast.literal_eval(modes)["Reason_think"])
    assert len(rows) == 1273
    result = []
    for i, r in enumerate(rows):
        prompt = inputs[i]["prompt"]
        assert len(r["choices"]) == 4 and 0 <= r["answer"] < 4
        result.append({"id": i, "prompt": prompt, "gold": r["answer"]})
    print("Rows", len(result), "distinct prompts", len({r["prompt"] for r in result}))
    with open(osp.join(ROOT, "inputs.json"), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
