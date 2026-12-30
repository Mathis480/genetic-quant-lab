"""Lösungen aus 05_ga.py auf ungesehenem, gemischtem Text, gepaart gegen das additive Optimum."""
import json
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor.aufbau import BEREICHE, mix
from quantlabor.bank import ZEHN, Bank, lade_gguf
from quantlabor.ga import Karte
from quantlabor.messung import Messer

JE, BPW = 8, 3.0
bank = Bank("modelle/rein_unsloth", ZEHN)
schaden = np.load("ergebnisse/schaden_mix.npz")["schaden"]
messer = Messer(bank, mix("end", JE))
start = b.additives_optimum(schaden, bank, bank.budget(BPW))
messer.setze(start)
basis = messer.kld_pro_stueck()
print(f"additives Optimum {BPW} Bit: {basis.mean():.4f}")


def zeile(name, k, suchtext=None):
    d = (k - basis) / basis.mean()
    je = ", ".join(f"{n} {v:+.0%}" for n, v in zip(BEREICHE, k.reshape(-1, JE).mean(1) / basis.reshape(-1, JE).mean(1) - 1))
    print(f"{name:22} {k.mean():.4f}  {d.mean():+6.1%} ± {d.std(ddof=1) / np.sqrt(len(d)):.1%}"
          + (f"  auf dem Suchtext {suchtext:+.1%}" if suchtext is not None else "") + f"  [{je}]", flush=True)


messer.setze_gguf(lade_gguf(f"modelle/basis_unsloth/ziel_{BPW}.gguf"))
zeile("llama.cpp", messer.kld_pro_stueck())
karte, muster = Karte(bank.namen), {}
for f in sorted(Path("ergebnisse/ga").glob(f"*_{BPW}_*.json")):
    e = json.loads(f.read_text())
    x = np.array([int(c) for c in e["gene"]])
    messer.setze(x)
    zeile(f.stem, messer.kld_pro_stueck(), e["ende"] / e["start"] - 1)
    muster[f.stem] = x - start
print("\nÄnderung gegenüber dem additiven Optimum, Mittel in Stufen: Embedding | je Tensorart (q k v o gate up down) | Schichtviertel")
for n, d in muster.items():
    g = d[karte.gen]
    print(f"{n:22} {d[karte.rest]} | {np.round(g.mean(0), 2)} | {np.round([v.mean() for v in np.array_split(g, 4)], 2)}")
if len(muster) > 1:
    m = np.array(list(muster.values()))
    print("Übereinstimmung der Änderungen (Korrelation):", *(f"\n  {z}" for z in np.round(np.corrcoef(m), 2)))
