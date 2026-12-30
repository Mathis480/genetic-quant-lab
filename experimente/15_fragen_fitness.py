"""Sagt der Abstand an der Antwortstelle voraus, welche Mischung bei Aufgaben einbricht?

Gemessen auf Trainingsfragen von ARC-Easy, verglichen mit den Endtest-Ergebnissen aus 09_schiedsrichter.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from quantlabor.aufbau import mix
from quantlabor.bank import ZEHN, Bank, lade_gguf
from quantlabor.fragen import Fragenmesser
from quantlabor.messung import Mehrmesser

ziel = Path("daten/fragen_suche.json")
if not ziel.exists():
    z = pq.read_table(hf_hub_download("allenai/ai2_arc", "ARC-Easy/train-00000-of-00001.parquet", repo_type="dataset")).to_pylist()
    ziel.write_text(json.dumps([{"frage": x["question"], "wahl": x["choices"]["text"], "richtig": x["choices"]["label"].index(x["answerKey"])}
                                for x in z if len(x["choices"]["text"]) == 4]))
fragen = json.loads(ziel.read_text())
test = {f["frage"] for f in json.loads(Path("daten/aufgaben.json").read_text())["fragen"]}
fragen = [f for f in fragen if f["frage"] not in test][:256]
bank = Bank("modelle/rein_unsloth", ZEHN)
messer = Mehrmesser(bank, mix("suche", 1))
fm = Fragenmesser(messer, AutoTokenizer.from_pretrained("modelle/original"), fragen)
print(len(fragen), "Fragen, mittlere Länge", np.mean([len(i) for i in fm.ids]).round())

zeilen = []
for datei, ort in ("schiedsrichter", None), ("schiedsrichter_dateien", "geraete"), ("schiedsrichter_embedding", "geraete"):
    d = np.load(f"ergebnisse/{datei}.npz")
    for i, n in enumerate(d["namen"]):
        n = str(n)
        if n == "additives Optimum":
            continue
        t = time.time()
        if ort or n == "llama.cpp":
            p = Path("modelle/basis_unsloth/ziel_3.0.gguf") if n in ("llama.cpp", "ziel_3.0") else Path(f"modelle/geraete/{n}.gguf")
            messer.setze_gguf(lade_gguf(p))
        else:
            messer.setze([int(c) for c in json.loads(Path(f"ergebnisse/{n}.json").read_text())["gene"]])
        t = time.time()
        m = fm.masse().mean(0)
        zeilen.append((n, d["masse"][i].mean(0)[0], *m, d["richtig"][i].mean(), d["wie_original"][i].mean()))
        print(f"{n:28} KL Text {zeilen[-1][1]:.3f} | Fragen: KL {m[0]:.3f}, andere Antwort {m[1]:.1%} | Endtest richtig {zeilen[-1][4]:.1%}, wie Original {zeilen[-1][5]:.1%} ({time.time() - t:.1f} s)", flush=True)
w = np.array([z[1:] for z in zeilen])
for j, n in enumerate(("KL Text", "KL Fragen", "andere Antwort")):
    print(f"{n:18} Rang mit richtig {spearmanr(w[:, j], w[:, 3])[0]:+.2f}, mit wie Original {spearmanr(w[:, j], w[:, 4])[0]:+.2f}")
