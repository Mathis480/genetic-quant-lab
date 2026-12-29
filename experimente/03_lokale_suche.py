"""Einfachster Gegner für jede GA: zufälliger größenneutraler Tausch, nur Verbesserungen behalten.

  uv run python experimente/03_lokale_suche.py --bpw 3.5 --messungen 120

Startet beim additiven Optimum. Das Ergebnis landet in ergebnisse/loesungen/ und wird von
02_vergleich.py auf ungesehenem Text geprüft.
"""
import argparse
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor.aufbau import lade, schadenstabelle

p = argparse.ArgumentParser()
p.add_argument("--bpw", type=float, default=3.5)
p.add_argument("--messungen", type=int, default=120)
p.add_argument("--seed", type=int, default=1)
a = p.parse_args()

bank, messer = lade()
schaden = schadenstabelle(bank, messer)
ziel = bank.budget(a.bpw)
rng = np.random.default_rng(a.seed)
x = b.additives_optimum(schaden, bank, ziel)
fx = start = messer.kld(x)
for n in range(1, a.messungen):
    y = b.tausche(rng, x, bank, ziel)
    fy = messer.kld(y)
    if fy < fx:
        x, fx = y, fy
        print(f"{n:5} {fx:.5f} ({fx / start - 1:+.1%})", flush=True)
ordner = Path("ergebnisse/loesungen")
ordner.mkdir(parents=True, exist_ok=True)
name = f"lokal_{a.bpw}_s{a.seed}_n{a.messungen}"
(ordner / f"{name}.txt").write_text("".join(map(str, x)))
print(f"{name}: {start:.4f} -> {fx:.4f}, {bank.groesse(x)} Bytes")
