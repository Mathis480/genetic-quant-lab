"""Was kostet es, nur die selten benutzten Experten gröber zu speichern (Q2_K statt Q4_K/Q6_K)?

Rangfolge aus experten_olmoe.npz (Stücke 0-23 je Bereich), Messung auf anderen Stücken. Nur Experten werden ersetzt.
  python experimente/19_experten_formate.py modelle/olmoe fein.gguf grob.gguf ergebnisse/experten_olmoe.npz ziel.json [einzeln]
Mit "einzeln" wird nur "alle fein" gemessen, z.B. für ein durchgehendes 3-Bit-Modell.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers import AutoModelForCausalLM

sys.path.insert(0, "src")
from quantlabor.aufbau import BEREICHE
from quantlabor.messung import stuecke

ordner, fein, grob, nutzung, ziel = sys.argv[1:6]
JE, AB = 6, 24
wahl = np.load(nutzung)["wahl"]  # Stück, Schicht, Position, Platz
S, E = wahl.shape[1], 64
zahl = np.stack([np.bincount(wahl[:, s].ravel(), minlength=E) for s in range(S)])  # Schicht, Experte
rang = zahl.argsort(1).argsort(1)  # 0 = seltenster je Schicht

token = torch.cat([stuecke(f"daten/mix_suche_{b}.txt", JE, ab=AB, modell=ordner) for b in BEREICHE])
m = AutoModelForCausalLM.from_pretrained(ordner, dtype=torch.bfloat16, device_map={"": 0}).eval()
dateien = [{t.name: t for t in GGUFReader(p).tensors if "_exps" in t.name} for p in (fein, grob)]
bytes_je = np.array([[sum(int(d[f"blk.{s}.ffn_{a}_exps.weight"].n_bytes) for a in ("gate", "up", "down")) / E for s in range(S)] for d in dateien])


@torch.inference_mode()
def logits():
    for i in range(0, len(token), 2):
        h = m.model(token[i:i + 2].cuda(), use_cache=False).last_hidden_state[:, 256:-1]
        yield torch.log_softmax(m.lm_head(h).float(), -1)


ref = [l.to(torch.float16).cpu() for l in logits()]


def messe():
    kl = []
    for r, l in zip(ref, logits()):
        r = r.cuda().float()
        kl.append((r.exp() * (r - l)).sum(-1).mean(-1).cpu())
    return torch.cat(kl).view(len(BEREICHE), JE).double().numpy()


def lade(s, e, f):
    def teil(a):
        t = dateien[f][f"blk.{s}.ffn_{a}_exps.weight"]
        return torch.from_numpy(np.ascontiguousarray(dequantize(t.data[e], t.tensor_type))).to(torch.bfloat16)
    return s, e, torch.cat([teil("gate"), teil("up")]), teil("down")


stand = np.full((S, E), -1)


@torch.inference_mode()
def setze(neu):
    neu = neu.astype(int)
    orte = np.argwhere(neu != stand)
    with ThreadPoolExecutor(8) as pool:
        for a in range(0, len(orte), 64):  # stückweise, damit der Arbeitsspeicher reicht
            for s, e, gu, d in pool.map(lambda o: lade(*o, neu[tuple(o)]), orte[a:a + 64]):
                x = m.model.layers[s].mlp.experts
                x.gate_up_proj[e].copy_(gu)
                x.down_proj[e].copy_(d)
    stand[:] = neu


rng = np.random.default_rng(1)
zufall = np.stack([rng.permutation(E) for _ in range(S)]) < 32
plan = [("alle fein", rang < 0), ("seltenste 25 % grob", rang < 16), ("seltenste 50 % grob", rang < 32),
        ("seltenste 75 % grob", rang < 48), ("alle grob", rang < 64), ("häufigste 50 % grob", rang >= 32), ("zufällige 50 % grob", zufall)]
if "einzeln" in sys.argv:
    plan = plan[:1]
erg = {}
for name, maske in plan:
    t = time.time()
    setze(maske)
    kl = messe()
    erg[name] = {"kl": kl.mean(), "je_bereich": dict(zip(BEREICHE, kl.mean(1).round(4).tolist())), "je_stueck": kl.round(5).tolist(),
                 "aufrufe_grob": float((zahl * maske).sum() / zahl.sum()),
                 "mib": float(np.where(maske, bytes_je[1][:, None], bytes_je[0][:, None]).sum() / 2**20)}
    print(f"{name:22s} KL {kl.mean():.4f}  Aufrufe grob {erg[name]['aufrufe_grob']:.0%}  {erg[name]['mib']:.0f} MiB  {erg[name]['je_bereich']}  {time.time() - t:.0f} s", flush=True)
    json.dump(erg, open(ziel, "w"), indent=1)
