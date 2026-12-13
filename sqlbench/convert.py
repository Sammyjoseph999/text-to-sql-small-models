"""Convert a LoRA adapter trained with mlx-lm into the PEFT format that transformers and TRL load.

MLX computes  y + scale * (x @ A) @ B   with A (in, r) and B (r, out);
PEFT computes y + (alpha / r) * B' A' x with A' (r, in) and B' (out, r).
So A' = A.T, B' = B.T and alpha = scale * r."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def mlx_to_peft(src: str | Path, dst: str | Path, base_model: str) -> dict:
    src, dst = Path(src), Path(dst)
    lora = json.loads((src / "adapter_config.json").read_text())["lora_parameters"]
    tensors, layers, modules = {}, set(), set()
    for key, value in load_file(src / "adapters.safetensors").items():
        path, part = key.rsplit(".", 1)
        name = {"lora_a": "lora_A", "lora_b": "lora_B"}[part]
        tensors[f"base_model.model.{path}.{name}.weight"] = np.ascontiguousarray(value.T)
        layers.add(int(path.split(".")[2]))
        modules.add(path.rsplit(".", 1)[1])
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
              "r": lora["rank"], "lora_alpha": round(lora["scale"] * lora["rank"]), "lora_dropout": 0.0, "bias": "none",
              "target_modules": sorted(modules), "layers_to_transform": sorted(layers), "layers_pattern": "layers",
              "inference_mode": True}
    dst.mkdir(parents=True, exist_ok=True)
    save_file(tensors, dst / "adapter_model.safetensors", metadata={"format": "pt"})
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return config
