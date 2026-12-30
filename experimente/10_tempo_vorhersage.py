"""Addieren sich Rechenzeiten? Aus reinen Modellen (ein Format überall) das Tempo gemischter Modelle vorhersagen.

Kosten je Gewicht und Format kommen aus ergebnisse/tempo/cpu_t4*.json, gemessen mit llama-bench.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from gguf import GGUFReader

zeit, anteil = defaultdict(list), {}


def tabelle(datei):
    """Gewichte je Tensorformat, nur Matrizen."""
    if datei not in anteil:
        n = defaultdict(int)
        for t in GGUFReader(datei).tensors:
            if sum(d > 1 for d in t.shape) == 2:
                n[t.tensor_type.name] += int(t.n_elements)
        anteil[datei] = n
    return anteil[datei]


for f in Path("ergebnisse/tempo").glob("cpu_t4*.json"):
    for r in json.loads(f.read_text()):
        zeit[r["model_filename"], "lesen" if r["n_prompt"] else "schreiben"].append(1000 / r["avg_ts"])
rein = sorted({d for d, _ in zeit if "/rein" in d})
gemischt = sorted({d for d, _ in zeit if "/rein" not in d})
arten = sorted({a for d in rein + gemischt for a in tabelle(d)})
print("Formate:", arten)
for was in "schreiben", "lesen":
    # Kleinste Quadrate auf den reinen Dateien. Fast jede besteht aus genau einem Format.
    A = np.array([[tabelle(d)[a] for a in arten] for d in rein]) / 1e6
    y = np.array([np.mean(zeit[d, was]) for d in rein])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"\n{was}: ms je Token und Milliarde Gewichte:", {a: round(float(1000 * v), 1) for a, v in zip(arten, c)})
    for d in gemischt:
        ist, soll = np.mean(zeit[d, was]), sum(tabelle(d)[a] / 1e6 * v for a, v in zip(arten, c))
        fehlt = [a for a in tabelle(d) if not any(tabelle(r)[a] for r in rein)]
        print(f"  {Path(d).stem:12} gemessen {1000 / ist:7.1f} Token/s, vorhergesagt {1000 / soll:7.1f} ({soll / ist - 1:+.1%} Zeit)", "ohne " + str(fehlt) if fehlt else "")
