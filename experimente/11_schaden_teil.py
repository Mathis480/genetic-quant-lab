"""Schaden einzelner Formate messen, aufteilbar auf mehrere Rechner.

  python experimente/11_schaden_teil.py --formate Q2_K Q3_K --teil 0 2    # jeder zweite Tensor ab 0
  python experimente/11_schaden_teil.py --formate Q4_K --teil 0 20        # Stichprobe zum Abgleich zweier Rechner

Gleicher Text und gleiche Rechnung wie in aufbau.schadenstabelle.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")  # läuft so auch ohne Installation des Pakets
from quantlabor.aufbau import mix
from quantlabor.bank import Bank
from quantlabor.messung import Messer

p = argparse.ArgumentParser()
p.add_argument("--formate", nargs="+", required=True)
p.add_argument("--teil", type=int, nargs=2, default=(0, 1), metavar=("AB", "SCHRITT"))
p.add_argument("--ziel", default=None)
a = p.parse_args()

bank = Bank("modelle/rein_unsloth", a.formate)
messer = Messer(bank, mix("suche", 4))
print("Kontrolle, Original gegen sich selbst:", messer.kld(np.full(len(bank), -1)), flush=True)
wahl, t = np.arange(len(bank))[a.teil[0]::a.teil[1]], time.time()
s = np.full((len(bank), len(a.formate)), np.nan)
for n, i in enumerate(wahl):
    for f in range(len(a.formate)):
        if f < bank.untergrenze[i]:
            continue
        x = np.full(len(bank), -1)
        x[i] = f
        s[i, f] = messer.kld(x)
    if n % 20 == 0:
        print(f"{n}/{len(wahl)} Tensoren, {time.time() - t:.0f} s", flush=True)
ziel = Path(a.ziel or f"ergebnisse/teil_{'-'.join(a.formate)}_{a.teil[0]}von{a.teil[1]}.npz")
ziel.parent.mkdir(exist_ok=True)
np.savez(ziel, schaden=s, namen=np.array(bank.namen), formate=np.array(a.formate), bytes=bank.bytes_)
print(f"fertig: {ziel}, {(time.time() - t) / max(1, np.isfinite(s).sum()):.2f} s pro Messung")
