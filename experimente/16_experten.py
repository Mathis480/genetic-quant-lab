"""Wie ungleich nutzt ein kleines MoE seine Experten? Speichert, welche Experten je Token gewählt werden.

  python experimente/16_experten.py modelle/olmoe ergebnisse/experten_olmoe.npz
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, "src")
from quantlabor.aufbau import BEREICHE
from quantlabor.messung import stuecke

ordner, ziel = sys.argv[1:3]
je = 24
k = AutoConfig.from_pretrained(ordner).num_experts_per_tok
token = torch.cat([stuecke(f"daten/mix_suche_{b}.txt", je, modell=ordner) for b in BEREICHE])
m = AutoModelForCausalLM.from_pretrained(ordner, dtype=torch.bfloat16, device_map={"": 0}).eval()
print("geladen,", round(torch.cuda.memory_allocated() / 1e9, 1), "GB", flush=True)
wahl, verlust, t = [], [], time.time()
with torch.inference_mode():
    for s in range(0, len(token), 4):
        x = token[s:s + 4].cuda()
        r = m(x, output_router_logits=True, use_cache=False)
        verlust.append(torch.nn.functional.cross_entropy(r.logits[:, :-1].flatten(0, 1).float(), x[:, 1:].flatten()).item())
        # je Schicht (Stücke * Token, Experten) -> gewählte Experten
        wahl.append(torch.stack([l.topk(k, -1).indices.view(len(x), -1, k) for l in r.router_logits], 1).to(torch.uint8).cpu())
        zahl = r.router_logits[0].shape[-1]
wahl = torch.cat(wahl).numpy()  # Stück, Schicht, Position, Platz
Path(ziel).parent.mkdir(exist_ok=True)
np.savez_compressed(ziel, wahl=wahl, experten=zahl, je=je, bereiche=np.array(BEREICHE))
print(wahl.shape, "Experten je Schicht:", zahl, f"Verlust {np.mean(verlust):.2f}, {time.time() - t:.0f} s")
