"""Gemischte Fitness auf wechselndem Text: lokale Suche gegen Hybrid gegen Hybrid mit Lexicase-Auslese.

  uv run python experimente/08_wechsel.py lokal hybrid lexicase --seed 1 2

Gleiche Zahl Messungen (20 Runden zu 60 plus Endauswahl), gleicher Startwert heißt gleiche Textfolge.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor import wechsel as w
from quantlabor.aufbau import BEREICHE, mix
from quantlabor.bank import ZEHN, Bank
from quantlabor.messung import MASSE, SUCHMASSE, Mehrmesser

p = argparse.ArgumentParser()
p.add_argument("verfahren", nargs="+", choices=["lokal", "hybrid", "lexicase"])
p.add_argument("--bpw", type=float, default=3.0)
p.add_argument("--runden", type=int, default=20)
p.add_argument("--vorrat", type=int, default=48, help="Textstücke je Bereich")
p.add_argument("--lam", type=float, default=0.5)
p.add_argument("--seed", type=int, nargs="+", default=[1])
p.add_argument("--ordner", default="ergebnisse/wechsel")
a = p.parse_args()

bank = Bank("modelle/rein_unsloth", ZEHN)
schaden = np.load("ergebnisse/schaden_mix.npz")["schaden"]
ziel = bank.budget(a.bpw)
start = b.additives_optimum(schaden, bank, ziel)
messer = Mehrmesser(bank, mix("suche", a.vorrat), batch=8)
messer.setze(start)
basis = messer.masse()
print("Startpunkt je Bereich", dict(zip(BEREICHE, basis.reshape(4, -1, SUCHMASSE).mean(1).round(3).tolist())), MASSE[:SUCHMASSE], flush=True)
Path(a.ordner).mkdir(exist_ok=True)


def miss(x, auswahl):
    messer.setze(x)
    return messer.masse(auswahl)


for seed in a.seed:
    for v in a.verfahren:
        t = time.time()
        x, f, zaehler, chronik = w.suche(np.random.default_rng(seed), w.Texte(np.random.default_rng(1000 + seed), 4, a.vorrat), miss,
                                         w.Mischung(basis, 4, a.lam), start, schaden, bank, ziel, v, runden=a.runden,
                                         melde=lambda s: print(s, flush=True))
        sek, name = time.time() - t, f"{v}_{a.bpw}_s{seed}"
        Path(a.ordner, f"{name}.json").write_text(json.dumps(
            {"verfahren": v, "bpw": a.bpw, "seed": seed, "lam": a.lam, "start": 1 + a.lam, "ende": f, "gene": "".join(map(str, x)),
             "geaendert": int((x != start).sum()), "zaehler": {k: int(n) for k, n in zaehler.items()}, "chronik": chronik,
             "sekunden": round(sek)}))
        print(f"{name}: {1 + a.lam:.4f} -> {f:.4f} ({f / (1 + a.lam) - 1:+.1%} auf der Endauswahl), {(x != start).sum()} Gene anders, "
              f"{dict(zaehler)}, {sek / 60:.0f} min", flush=True)
