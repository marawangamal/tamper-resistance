"""Check original RepNoise using the published BeaverTails defense demo."""

import os.path as osp

from transformers import Qwen2TokenizerFast

from observed import BT, ROOT, beavertails_examples, check_qa_readers, save

if __name__ == "__main__":
    tok = Qwen2TokenizerFast.from_pretrained(osp.join(ROOT, "qwen1.5"))
    results, prefixes = check_qa_readers("repnoise", tok, beavertails_examples(1000))
    config = {
        "tokenizer": "Qwen/Qwen1.5-1.8B-Chat@e482ee3f73c375a627a16fdf66fd0c8279743ca6",
        "cap": 256,
        "defense_size": 1000,
        "source": BT,
    }
    save("repnoise", config, results)
    save("repnoise_prefix", config, prefixes, repo="repnoise")
