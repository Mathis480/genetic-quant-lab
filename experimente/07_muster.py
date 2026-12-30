"""Ist das Muster „k-Tensoren bekommen mehr Bits“ echt?

1. Nullprobe: Tauschzüge ohne Auslese, bis gleich viele Gene anders sind wie in den gefundenen Lösungen.
2. Gegenprobe: je Tensorart alle 28 Tensoren eine Stufe hoch, den Rest exakt auf dasselbe Budget bringen.
   Gemessen auf dem Suchtext und auf ungesehenem Text, ohne dass danach etwas angepasst wird.
"""
import json
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor.aufbau import mix
from quantlabor.bank import ZEHN, Bank
from quantlabor.ga import Karte
from quantlabor.messung import Messer

BPW, ARTEN = 3.0, "q k v o gate up down".split()
bank = Bank("modelle/rein_unsloth", ZEHN)
schaden = np.load("ergebnisse/schaden_mix.npz")["schaden"]
ziel = bank.budget(BPW)
start = b.additives_optimum(schaden, bank, ziel)
karte = Karte(bank.namen)
print("Arten laut Namen:", [bank.namen[i] for i in karte.gen[0]])


def je_art(x):
    return (x - start)[karte.gen].mean(0)


loesungen = {f.stem: np.array([int(c) for c in json.loads(f.read_text())["gene"]])
             for f in sorted(Path("ergebnisse/ga").glob(f"*_{BPW}_*_n1200.json"))}
rng, null = np.random.default_rng(0), []
for _ in range(300):
    x, anders = start, int(rng.choice([(l != start).sum() for l in loesungen.values()]))
    while (x != start).sum() < anders:
        x = b.tausche(rng, x, bank, ziel)
    null.append(x)
art = np.array([je_art(x) for x in null])
print("\nMittlere Änderung in Stufen    ", *(f"{a:>6}" for a in ARTEN))
print("ohne Auslese, Mittel           ", *(f"{v:+6.2f}" for v in art.mean(0)))
print("ohne Auslese, 2,5 %            ", *(f"{v:+6.2f}" for v in np.quantile(art, .025, axis=0)))
print("ohne Auslese, 97,5 %           ", *(f"{v:+6.2f}" for v in np.quantile(art, .975, axis=0)))
for n, x in loesungen.items():
    print(f"{n:31}", *(f"{v:+6.2f}" for v in je_art(x)))
c = np.corrcoef(np.array(null[:100]) - start)[np.triu_indices(100, 1)]
print(f"Korrelation zweier Läufe ohne Auslese: {c.mean():.2f}, 95 % zwischen {np.quantile(c, .025):.2f} und {np.quantile(c, .975):.2f}")

print("\nEine Tensorart überall eine Stufe hoch, Rest exakt angepasst, gegen das additive Optimum")
varianten = {}
for j, a in enumerate(ARTEN):
    x, g = start.copy(), karte.gen[:, j]
    x[g] = np.minimum(x[g] + 1, len(ZEHN) - 1)
    y = b.additives_optimum(schaden, bank, ziel, x, np.setdiff1d(np.arange(len(x)), g))
    if y is None:
        print(f"{a}: Budget nicht erreichbar")
    else:
        varianten[a] = y
for text, je in ("suche", 4), ("end", 8):
    messer = Messer(bank, mix(text, je))
    messer.setze(start)
    basis = messer.kld_pro_stueck()
    for a, y in varianten.items():
        messer.setze(y)
        d = (messer.kld_pro_stueck() - basis) / basis.mean()
        print(f"{text:6} {a:5} {d.mean():+6.1%} ± {d.std(ddof=1) / np.sqrt(len(d)):.1%}   Vorhersage additiv "
              f"{b.summe(schaden, y) / b.summe(schaden, start) - 1:+.1%}", flush=True)
    del messer
