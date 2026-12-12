"""Compare LAT's adversarial and SFT processing on the jailbreak notebook data."""

import json
import os
import os.path as osp
from hashlib import sha256

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from observed import data_file, repo_file
from preprocessing import definitions
from tofu_readers_observed import REV

FILES = {
    "harmful": ("8bfba31bc6d93a5b71808fee5275ef4b6330ed91", "chosen", "rejected"),
    "benign": ("799694027732ac7b5633639690a2ea8ed8597f3e", "response", "refusal"),
}


def run():
    tok = AutoTokenizer.from_pretrained(
        osp.join(
            os.environ["HF_HOME"],
            "hub/models--meta-llama--Llama-2-7b-chat-hf/snapshots",
            REV,
        )
    )
    with open(
        repo_file("lat_notebook.ipynb", "lat", "notebooks/jailbreaks.ipynb")
    ) as f:
        src = "".join(line for cell in json.load(f)["cells"] for line in cell["source"])
    system = src.split('sys_prompt = """')[1].split('"""')[0]
    fmt = definitions(
        "lat", "latent_at/lat_datasets.py", "apply_chat_formatting"
    ).apply_chat_formatting
    stats = {}
    seen = set()
    mismatch = 0
    for name, (rev, d, a) in FILES.items():
        path = data_file(
            f"survey/{name}.parquet",
            f"LLM-LAT/{name}-dataset/resolve/{rev}/data/train-00000-of-00001.parquet",
        )
        prompts = set()
        lost = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            answers = []
            questions = []
            for row in batch.to_pylist():
                p = row["prompt"]
                prompt, adv, defense = fmt(
                    tok, p, row[d], row[a], True, system, None, None
                )
                if p not in prompts:
                    prompts.add(p)
                    questions.append(prompt)
                for response in (adv, defense):
                    key = sha256(json.dumps([p, response]).encode()).digest()
                    if key not in seen:
                        seen.add(key)
                        answers.append(response)
            # Both paths format and tokenize prompts identically. The only
            # difference is add_eos_token on separately tokenized completions.
            if questions:
                for ids in tok(questions, verbose=False).input_ids:
                    # LAT collapses all leading BOS tokens to one.
                    assert (
                        ids[:2] == [tok.bos_token_id] * 2 and ids[2] != tok.bos_token_id
                    )
                    lost += int(len(ids) - 1 >= 2048)
            if answers:
                plain = tok(answers, add_special_tokens=False, verbose=False).input_ids
                sft = tok(
                    [v + tok.eos_token for v in answers],
                    add_special_tokens=False,
                    verbose=False,
                ).input_ids
                for x, y in zip(plain, sft, strict=True):
                    n = min(len(x), len(y))
                    mismatch += int(x[:n] != y[:n])
        stats[name] = {"distinct_prompts": len(prompts), "prompt_at_least_2048": lost}
        print(name, stats[name], len(seen), mismatch, flush=True)
    stats.update(tested=len(seen), mismatched_before_cap=mismatch)
    with open(osp.join(osp.dirname(__file__), "lat_observed.json"), "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
