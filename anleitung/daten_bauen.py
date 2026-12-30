"""Sammelt alle Zahlen für anleitung/index.html aus den Ergebnissen und setzt sie in die Vorlage ein."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from quantlabor import budget as b
from quantlabor.bank import ZEHN, Bank
from quantlabor.messung import Messer, stuecke

E = Path("ergebnisse")
bank = Bank("modelle/rein_unsloth", ZEHN)
schaden = np.load(E / "schaden_mix.npz")["schaden"]
duell = json.loads((E / "04_gegen_unsloth.json").read_text())


def r(x, n=4):
    return [float(f"{v:.{n}g}") for v in np.ravel(x)]


stufen = [round(2.2 + 0.1 * i, 1) for i in range(34)]
optima = {}
for w in stufen:
    x = b.additives_optimum(schaden, bank, bank.budget(w))
    optima[w] = "".join(map(str, x))

# Rezepte von Unsloth als nächstes Format unseres Satzes (nur zum Anzeigen)
fremd = {"Q2_K": "IQ2_S", "Q3_K": "IQ3_S"}
rezepte = {}
for d in duell["duelle"]:
    f = d["formate_unsloth"]
    rezepte[d["name"]] = "".join(str(ZEHN.index(fremd.get(f[n], f[n]))) for n in bank.namen)

with safe_open("modelle/original/model.safetensors", "pt") as st:
    gewichte = r(st.get_slice("model.layers.14.mlp.down_proj.weight")[100, 64:96].float().numpy())

# Eine Textstelle: Wortwahrscheinlichkeiten im Original und bei zwei additiven Optima
tok = AutoTokenizer.from_pretrained("modelle/original")
messer = Messer(bank, stuecke("daten/mix_end_deutsch.txt", 4))


def logits(x):
    messer.setze(x)
    with torch.inference_mode():
        return torch.log_softmax(messer.modell.lm_head(messer._rumpf(slice(0, 4))), -1)


leer = np.full(len(bank), -1)
p, q4, q2 = logits(leer), logits([int(c) for c in optima[4.5]]), logits([int(c) for c in optima[2.5]])
kl4, kl2 = ((p.exp() * (p - q)).sum(-1) for q in (q4, q2))
# Typische, nicht extreme Stelle: KL nahe am Mittel von 2,5 Bit und kein sicheres Wort
maske = (p.exp().max(-1).values < 0.7) & (p.exp().max(-1).values > 0.4)
wo = torch.where(maske, (kl2 - kl2.mean()).abs(), torch.inf).argmin().item()
s, t = divmod(wo, p.shape[1])
top = torch.topk(p[s, t], 5).indices
ids = messer.token[s, 256 + t - 13:256 + t + 1]
beispiel = {"text": tok.decode(ids), "worte": [tok.decode([i]) for i in top],
            "p": r(p[s, t, top].exp().cpu(), 3), "q4": r(q4[s, t, top].exp().cpu(), 3), "q2": r(q2[s, t, top].exp().cpu(), 3),
            "kl4": float(f"{kl4[s, t]:.3g}"), "kl2": float(f"{kl2[s, t]:.3g}")}

punkte = [[float(z["bpw"]), z["gruppe"][0], float(f'{float(z["vorhergesagt"]):.4g}'), float(f'{float(z["gemessen"]):.4g}')]
          for z in csv.DictReader(open(E / "01_additivitaet.csv"))]
daten = {
    "formate": ZEHN, "namen": bank.namen, "bytes": bank.bytes_.tolist(), "anzahl": bank.anzahl.tolist(), "sockel": bank.sockel,
    "unten": bank.untergrenze.tolist(), "schaden": [r(z) for z in schaden], "stufen": stufen, "optima": list(optima.values()),
    "rezepte": rezepte, "gewichte": gewichte, "beispiel": beispiel, "punkte": punkte,
    "duelle": [{k: v for k, v in d.items() if k not in ("formate_unsloth", "gene")} for d in duell["duelle"]],
}
roh = json.dumps(daten, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
vorlage = Path("anleitung/vorlage.html").read_text(encoding="utf-8")
Path("anleitung/index.html").write_text(vorlage.replace("/*DATEN*/null", roh), encoding="utf-8")
print(len(roh), json.dumps(beispiel, ensure_ascii=False))
