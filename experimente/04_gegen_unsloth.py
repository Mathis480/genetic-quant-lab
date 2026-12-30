"""Faires Duell mit Unsloth: gleiche Gewichte, gleiche Importance Matrix, gleiche Dateigröße.

Schäden gemessen auf gemischtem Suchtext, verglichen auf gemischtem, ungesehenem Endtext
(Wikipedia, Chat, Code, Deutsch). Übrig bleibt als Unterschied, wie die Bits verteilt sind.
Dritter Teilnehmer: llama.cpp --target-size mit denselben Zutaten (scripts/5_llamacpp_gleiche_zutaten.sh).
"""
import json
from pathlib import Path

import numpy as np

from quantlabor import budget as b
from quantlabor.aufbau import BEREICHE, mix, schadenstabelle
from quantlabor.bank import ZEHN, Bank, lade_gguf
from quantlabor.messung import Messer

JE = 8
bank = Bank("modelle/rein_unsloth", ZEHN)
messer = Messer(bank, mix("suche", 4))
schaden = schadenstabelle(bank, messer, "ergebnisse/schaden_mix.npz")
del messer

messer = Messer(bank, mix("end", JE))
aus = []
for name in ("UD-IQ2_M", "UD-Q2_K_XL", "UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"):
    datei = Path(f"modelle/unsloth/Qwen3-0.6B-{name}.gguf")
    tensoren = lade_gguf(datei)
    messer.setze_gguf(tensoren)
    ihrs = messer.kld_pro_stueck()
    x = b.additives_optimum(schaden, bank, datei.stat().st_size)
    messer.setze(x)
    unseres = messer.kld_pro_stueck()
    messer.setze_gguf(lade_gguf(f"modelle/basis_unsloth/{name}.gguf"))
    llama = messer.kld_pro_stueck()
    d = unseres - ihrs
    d2 = unseres - llama
    z = {"name": name, "bytes_unsloth": datei.stat().st_size, "bytes_wir": bank.groesse(x),
         "unsloth": ihrs.mean(), "wir": unseres.mean(), "llama": llama.mean(),
         "se_llama": d2.std(ddof=1) / np.sqrt(len(d2)), "se_diff": d.std(ddof=1) / np.sqrt(len(d)),
         "unsloth_bereich": ihrs.reshape(-1, JE).mean(1).tolist(), "wir_bereich": unseres.reshape(-1, JE).mean(1).tolist(),
         "gene": "".join(map(str, x)), "formate_unsloth": {n: f for n, (f, _) in tensoren.items() if f != "F32"}}
    # Gegenprobe: Unsloths Rezept aus unseren Bausteinen. Gleicher Wert = der Unterschied liegt an der Verteilung.
    rezept = [tensoren[n][0] for n in bank.namen]
    if set(rezept) <= set(ZEHN):
        messer.setze([ZEHN.index(f) for f in rezept])
        z["nachbau"] = messer.kld_pro_stueck().mean()
    aus.append(z)
    je = ", ".join(f"{n} {w / u - 1:+.0%}" for n, u, w in zip(BEREICHE, z["unsloth_bereich"], z["wir_bereich"]))
    print(f"{name:11} {z['bytes_unsloth'] / 1e6:5.1f} MB  Unsloth {z['unsloth']:.4f}  wir {z['wir']:.4f} "
          f"({z['wir'] / z['unsloth'] - 1:+.1%} ± {z['se_diff'] / z['unsloth']:.1%})  [{je}]  "
          f"llama.cpp {z['llama']:.4f} (wir {z['wir'] / z['llama'] - 1:+.1%} ± {z['se_llama'] / z['llama']:.1%})"
          + (f"  Nachbau {z['nachbau']:.4f}" if "nachbau" in z else ""), flush=True)
Path("ergebnisse/04_gegen_unsloth.json").write_text(json.dumps({"formate": ZEHN, "namen": bank.namen, "duelle": aus}, indent=1))
