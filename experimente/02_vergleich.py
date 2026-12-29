"""Endvergleich auf ungesehenem Text: additives Optimum, llama.cpp --target-size und fertige Quants.

Eigene Lösungen aus einer Suche: ergebnisse/loesungen/<name>.txt mit den Genen als Ziffernfolge.
"""
import csv
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor.aufbau import lade
from quantlabor.bank import lade_gguf

STUECKE = 32
bank, messer = lade(STUECKE, "daten/endtest.txt")
schaden = np.load("ergebnisse/schaden.npz")["schaden"]
zeilen, je_stueck = [], {}


def notiere(name, groesse):
    k = je_stueck[name] = messer.kld_pro_stueck()
    zeilen.append((name, groesse, k.mean(), k.std(ddof=1) / np.sqrt(len(k))))


for bpw in (4.5, 3.5, 3.0):
    x = b.additives_optimum(schaden, bank, bank.budget(bpw))
    messer.setze(x)
    notiere(f"additives Optimum {bpw}", bank.groesse(x))
for f in sorted(Path("ergebnisse/loesungen").glob("*.txt")):
    x = np.array([int(c) for c in f.read_text().strip()])
    messer.setze(x)
    notiere(f"Suche {f.stem}", bank.groesse(x))
for ordner in ("modelle/rein", "modelle/basis", "modelle/unsloth"):
    for f in sorted(Path(ordner).glob("*.gguf")):
        if "BF16" in f.name:
            continue
        messer.setze_gguf(lade_gguf(f))
        notiere(f"{f.parent.name}/{f.stem}", f.stat().st_size)
zeilen.sort(key=lambda z: z[1])
with open("ergebnisse/02_vergleich.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["modell", "bytes", "kld", "standardfehler"])
    w.writerows(zeilen)
for n, g, k, s in zeilen:
    print(f"{g / 1e6:7.1f} MB  KLD {k:.4f} ± {s:.4f}  {n}")

# Gleicher Text für alle, deshalb zählen die Differenzen pro Textstück
print("\nGepaart gegen das additive Optimum (negativ = besser):")
for bpw in (4.5, 3.5, 3.0):
    basis = je_stueck[f"additives Optimum {bpw}"]
    for name, k in je_stueck.items():
        if name.startswith((f"Suche lokal_{bpw}", f"basis/ziel_{bpw}", f"basis/ziel6_{bpw}")):
            d = k - basis
            print(f"  {name:28} {d.mean() / basis.mean():+6.1%} ± {d.std(ddof=1) / np.sqrt(len(d)) / basis.mean():.1%}")
