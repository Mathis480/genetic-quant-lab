"""Prüft, ob das BF16-GGUF Bit für Bit dieselben Gewichte enthält wie das Original von Qwen."""
import numpy as np
import torch
from gguf import GGUFReader
from safetensors import safe_open

from quantlabor.bank import hf_name

abweichend = []
with safe_open("modelle/original/model.safetensors", "pt") as st:
    tensoren = GGUFReader("modelle/unsloth/Qwen3-0.6B-BF16.gguf").tensors
    for t in tensoren:
        orig = st.get_tensor(hf_name(t.name))
        if t.tensor_type.name == "BF16":
            gleich = np.array_equal(orig.view(torch.uint16).numpy().ravel(), np.asarray(t.data).view(np.uint16).ravel())
        else:
            gleich = np.array_equal(orig.float().numpy().ravel(), np.asarray(t.data, dtype=np.float32).ravel())
        if not gleich:
            abweichend.append(t.name)
if abweichend:
    raise SystemExit(f"Gewichte weichen ab: {abweichend[:5]} ({len(abweichend)} Tensoren)")
print(f"{len(tensoren)} Tensoren identisch mit dem Original")
