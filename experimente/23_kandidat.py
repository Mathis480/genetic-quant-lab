"""Aus beiden Läufen von 22_letzter_test.py den einen Kandidaten nach Prüffitness wählen und als Datei bauen, dazu die Mischung ohne Suche."""
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "experimente")
baue = importlib.import_module("13_echte_dateien").baue
laeufe = [json.loads(Path(f"ergebnisse/22_seed{s}.json").read_text()) for s in (1, 2)]
alle = [(k["fitness"], d["seed"], k) for d in laeufe for k in d["kandidaten"] if k["name"] != "ohne Suche"]
_, seed, sieger = min(alle, key=lambda a: a[0])
print(f"Kandidat: Lauf {seed}, {sieger['name']}, Prüffitness {sieger['fitness']:.3f}")
d = laeufe[0]
for name, k in ("kandidat", sieger), ("ohne_suche", d["kandidaten"][0]):
    formate = {n: d["formate"][g] for n, g in zip(d["namen"], k["gene"])}
    baue(formate, name)
    print("  ", dict(Counter(formate.values()).most_common()), "Embedding", formate["token_embd.weight"])
