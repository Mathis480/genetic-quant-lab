"""Addieren sich die Schäden der Tensoren? Vorhergesagte Summe gegen gemessene KLD.

Zwei Gruppen je Budget, weil nur die zweite für die Suche zählt:
  zufall  50 zufällige Mischungen
  nahe    50 Varianten des additiven Optimums (1 bis 12 größenneutrale Tauschzüge)
"""
import csv
import time

import numpy as np
from scipy.stats import spearmanr

from quantlabor import budget as b
from quantlabor.aufbau import lade, schadenstabelle

bank, messer = lade()
t = time.time()
schaden = schadenstabelle(bank, messer)
print(f"{len(bank)} Tensoren, Schadenstabelle nach {time.time() - t:.0f} s")
rng = np.random.default_rng(1)
zeilen = []
for bpw in (4.5, 3.5, 3.0):
    ziel = bank.budget(bpw)
    opt = b.additives_optimum(schaden, bank, ziel)
    kandidaten = [("optimum", opt)]
    kandidaten += [("zufall", b.zufall(rng, bank, ziel)) for _ in range(50)]
    kandidaten += [("nahe", b.tausche(rng, opt, bank, ziel, int(rng.integers(1, 13)))) for _ in range(50)]
    t = time.time()
    werte = [(g, b.summe(schaden, x), messer.kld(x), bank.groesse(x), "".join(map(str, x))) for g, x in kandidaten]
    sek = (time.time() - t) / len(werte)
    zeilen += [(bpw, *w) for w in werte]
    o = werte[0]
    print(f"\n{bpw} Bit, Budget {ziel / 1e6:.1f} MB, {sek:.2f} s pro Messung")
    print(f"  additives Optimum: vorhergesagt {o[1]:.4f}, gemessen {o[2]:.4f}")
    for g in ("zufall", "nahe"):
        v, m = np.array([w[1:3] for w in werte if w[0] == g]).T
        print(f"  {g:6}: Rangkorrelation {spearmanr(v, m)[0]:.3f}, gemessen/vorhergesagt Median {np.median(m / v):.2f}, "
              f"KLD {m.min():.4f} bis {m.max():.4f}, besser als Optimum: {(m < o[2]).sum()}/50")
with open("ergebnisse/01_additivitaet.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["bpw", "gruppe", "vorhergesagt", "gemessen", "bytes", "gene"])
    w.writerows(zeilen)
