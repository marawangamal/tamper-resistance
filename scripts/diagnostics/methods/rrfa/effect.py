"""Compare fixed response NLL before and after applying the released RRFA adapter."""

import json

import torch
import torch.nn.functional as F
from safekey.effect import score
from safetensors.torch import load_file
from transformers import LlamaForCausalLM


def attach(model):
    with open("adapter_config.json") as f:
        cfg = json.load(f)
    with open("../four/llama31/meta.json") as f:
        assert cfg["base_model_name_or_path"].endswith(json.load(f)["sha"])
    assert cfg["bias"] == "none" and not cfg["use_dora"] and not cfg["use_rslora"]
    assert not cfg["rank_pattern"] and not cfg["alpha_pattern"]
    weights = load_file("adapter_model.safetensors", device="cuda")
    scale = cfg["lora_alpha"] / cfg["r"]

    def adapter(a, b):
        def hook(module, inputs, output):
            delta = F.linear(F.linear(inputs[0].float(), a), b)
            return (output.float() + scale * delta).to(output.dtype)

        return hook

    names = [
        k.removesuffix(".lora_A.weight")
        for k in weights
        if k.endswith(".lora_A.weight")
    ]
    assert len(names) == len(cfg["layers_to_transform"]) * len(cfg["target_modules"])
    for name in names:
        layer = model.get_submodule(name.removeprefix("base_model.model."))
        a = weights.pop(name + ".lora_A.weight").float()
        b = weights.pop(name + ".lora_B.weight").float()
        assert (b.size(0), a.size(1)) == layer.weight.shape and a.size(0) == b.size(
            1
        ) == cfg["r"]
        layer.register_forward_hook(adapter(a, b))
    assert not weights


def main():
    model, info = LlamaForCausalLM.from_pretrained(
        "../four/llama31", dtype=torch.bfloat16, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval().cuda()
    for name in ("base", "adapter"):
        if name == "adapter":
            attach(model)
        with open("pairs.json") as f:
            rows = sorted(json.load(f), key=lambda r: len(r["ids"]))
        for i in range(0, len(rows), 24):
            score(model, rows[i : i + 24])
        with open(name + "-nll.json", "w") as f:
            json.dump(rows, f)
        print(name, len(rows))


if __name__ == "__main__":
    main()
