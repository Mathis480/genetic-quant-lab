"""Wo entsteht der Einbruch der schnellen Mischung? Von der guten Datei aus je einen Block austauschen."""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from quantlabor.aufbau import mix
from quantlabor.bank import ZEHN, Bank, hf_name, lade_gguf
from quantlabor.fragen import Fragenmesser
from quantlabor.ga import ARTEN
from quantlabor.messung import Mehrmesser

test = {f["frage"] for f in json.loads(Path("daten/aufgaben.json").read_text())["fragen"]}
fragen = [f for f in json.loads(Path("daten/fragen_suche.json").read_text()) if f["frage"] not in test][:192]
messer = Mehrmesser(Bank("modelle/rein_unsloth", ZEHN), mix("suche", 2))
fm = Fragenmesser(messer, AutoTokenizer.from_pretrained("modelle/original"), fragen)
gut, schlecht = (lade_gguf(f"modelle/geraete/{n}.gguf") for n in ("groesse", "cpu175"))


def setze(namen, quelle):
    with torch.no_grad():
        for n in namen:
            messer.param[hf_name(n)].copy_(quelle[n][1])


matrizen = [n for n, (_, w) in gut.items() if w.dim() == 2]
bloecke = {"nichts": [], "alles": matrizen, "Embedding": ["token_embd.weight"]}
bloecke |= {f"Schicht {a}-{a + 3}": [n for n in matrizen if n[:4] == "blk." and a <= int(n.split(".")[1]) < a + 4] for a in range(0, 28, 4)}
bloecke |= {a: [n for n in matrizen if f".{a}." in n] for a in ARTEN}
messer.setze_gguf(gut)
null = None
for name, tensoren in bloecke.items():
    setze(tensoren, schlecht)
    m, kl = fm.masse(), messer.masse()[:, 0].mean()
    null = m if null is None else null
    d = m - null
    print(f"{name:14} KL Text {kl:.3f} | Fragen: KL {m[:, 0].mean():.3f}, andere Antwort {m[:, 1].mean():.1%} "
          f"({d[:, 1].mean():+.1%} ± {d[:, 1].std(ddof=1) / len(d) ** .5:.1%})", flush=True)
    setze(tensoren, gut)
