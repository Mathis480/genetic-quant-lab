"""Fertige GGUF-Dateien auf ungesehenem Text vergleichen, gepaart gegen die erste Datei."""
import sys

import numpy as np

sys.path.insert(0, "src")
from quantlabor.aufbau import mix
from quantlabor.bank import lade_gguf
from quantlabor.messung import MASSE, Mehrmesser

je, *dateien = sys.argv[1:]
messer = Mehrmesser(None, mix("end", int(je)), batch=8)
basis = None
for d in dateien:
    messer.setze_gguf(lade_gguf(d))
    m = messer.masse(alle=True)
    basis = m if basis is None else basis
    v = (m - basis) / basis.mean(0)
    print(d.replace("\\", "/").split("/")[-1], f"KL {m[:, 0].mean():.4f} |", ", ".join(
        f"{n} {a:+.1%} ± {b:.1%}" for n, a, b in zip(MASSE, v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v)))), flush=True)
