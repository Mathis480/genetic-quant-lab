"""Suche auf der gemessenen KLD: GA mit zwei Reparaturen gegen einfache lokale Suche.

  uv run python experimente/05_ga.py exakt --bpw 3.0 --messungen 400 --seed 1

Alle Verfahren starten beim additiven Optimum und bekommen gleich viele Messungen auf gleichem Text.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor import ga
from quantlabor.aufbau import mix, schadenstabelle
from quantlabor.bank import ZEHN, Bank
from quantlabor.messung import Messer

p = argparse.ArgumentParser()
p.add_argument("verfahren", nargs="+", choices=["zufall", "exakt", "lokal", "hybrid"])
p.add_argument("--bpw", type=float, default=3.0)
p.add_argument("--messungen", type=int, default=400)
p.add_argument("--seed", type=int, nargs="+", default=[1])
a = p.parse_args()

bank = Bank("modelle/rein_unsloth", ZEHN)
messer = Messer(bank, mix("suche", 4))
schaden = schadenstabelle(bank, messer, "ergebnisse/schaden_mix.npz")
ziel = bank.budget(a.bpw)
start = b.additives_optimum(schaden, bank, ziel)
f0 = messer.kld(start)
Path("ergebnisse/ga").mkdir(exist_ok=True)


def lokal(rng):
    x, fx, verlauf = start, f0, [f0]
    while len(verlauf) < a.messungen:
        y = b.tausche(rng, x, bank, ziel)
        fy = messer.kld(y)
        if fy < fx:
            x, fx = y, fy
        verlauf.append(fx)
    return x, fx, verlauf, {}


for seed in a.seed:
    for v in a.verfahren:
        rng, t, chronik = np.random.default_rng(seed), time.time(), []
        if v == "lokal":
            x, fx, verlauf, zaehler = lokal(rng)
        elif v == "hybrid":
            x, fx, verlauf, zaehler, chronik = ga.suche_hybrid(rng, messer.kld, start, schaden, bank, ziel, a.messungen)
        else:
            x, fx, verlauf, zaehler = ga.suche(rng, messer.kld, start, schaden, bank, ziel, v, a.messungen)
        sek = time.time() - t
        name = f"{v}_{a.bpw}_s{seed}_n{a.messungen}"
        Path(f"ergebnisse/ga/{name}.json").write_text(json.dumps(
            {"verfahren": v, "bpw": a.bpw, "seed": seed, "messungen": a.messungen, "start": f0, "ende": fx,
             "gene": "".join(map(str, x)), "geaendert": int((x != start).sum()), "verlauf": [round(w, 5) for w in verlauf],
             "zaehler": {k: int(n) for k, n in zaehler.items()}, "chronik": chronik, "sekunden": round(sek)}))
        print(f"{name}: {f0:.4f} -> {fx:.4f} ({fx / f0 - 1:+.1%}), {(x != start).sum()} Gene anders, {dict(zaehler)}, "
              f"{sek / a.messungen:.2f} s pro Messung", flush=True)
