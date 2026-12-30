"""Rechnerische Vorhersage: Wie schnell wäre ein Expertencache, wenn seltene Experten grob gespeichert sind?

Spielt die aufgezeichnete Expertenwahl durch einen Cache mit fester Größe in MiB (verdrängt wird, wer am längsten unbenutzt ist).
Zeit je Token = Zeit ganz auf der Karte + Fehltreffer * Zeit je Fehltreffer. Geeicht an Messungen aus 18_experten_tempo.py.
"""
import json
from collections import OrderedDict

import numpy as np

wahl = np.load("ergebnisse/experten_olmoe.npz")["wahl"]
S, E = wahl.shape[1], 64
zahl = np.stack([np.bincount(wahl[:, s].ravel(), minlength=E) for s in range(S)])
rang = zahl.argsort(1).argsort(1)
MIB = (3720 / 1024, 2224 / 1024)  # je Experte fein, grob
m4, m2 = (json.load(open(f"ergebnisse/experten_tempo_3060{e}.json")) for e in ("", "_q2"))
ms = lambda m, n: 1000 / m[n]["mittel"]
gpu = (ms(m4, "alles_gpu"), ms(m2, "alles_gpu"))
cpu = tuple((ms(m, "alles_cpu") - g) / 128 for m, g in zip((m4, m2), gpu))  # je Expertenaufruf


def fehltreffer(maske, budget):
    """Mittlere Fehltreffer je Token (fein, grob). Je Bereich 6 Stücke, das erste füllt den Cache."""
    je = np.zeros(2)
    n = 0
    for b in range(4):
        cache, voll = OrderedDict(), 0.0
        for i, st in enumerate(wahl[b * 24:b * 24 + 6]):
            for t in range(st.shape[1]):
                for s in range(S):
                    for e in st[s, t].tolist():
                        k = (s, e)
                        if k in cache:
                            cache.move_to_end(k)
                            continue
                        g = int(maske[s, e])
                        if i:
                            je[g] += 1
                        voll += MIB[g]
                        cache[k] = MIB[g]
                        while voll > budget:
                            voll -= cache.popitem(last=False)[1]
            n += st.shape[1] if i else 0
    return je / n


for budget, name in ((930, "25"), (1860, "50")):
    print(f"--- {budget} MiB")
    for titel, maske in (("alle fein", rang < 0), ("seltenste 50 % grob", rang < 32), ("seltenste 75 % grob", rang < 48), ("alle grob", rang < 64)):
        f = fehltreffer(maske, budget)
        anteil = (zahl * maske).sum() / zahl.sum()
        t = gpu[0] * (1 - anteil) + gpu[1] * anteil + f @ np.array(cpu)
        m = {"alle fein": m4, "alle grob": m2}.get(titel)
        gemessen = max(v["mittel"] for k, v in m.items() if k.startswith(f"cache_{name}")) if m else None
        print(f"{titel:21s} Treffer {1 - f.sum() / 128:.0%}  vorhergesagt {1000 / t:.0f} Tok/s  gemessen {gemessen}")
