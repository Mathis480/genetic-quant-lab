"""Schreibtempo eines laufenden Strata-Servers, gleiche Texte und Länge wie 21_strata_cache.py.

  python experimente/24_strata_messen.py http://127.0.0.1:8090 engine.log [ziel.json]
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

url, log = sys.argv[1], Path(sys.argv[2])
modell = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][0]["id"]
erg = {"modell": modell}
BEREICHE = ("wiki", "deutsch", "code", "chat")
for runde in ("warm", "mess"):
    for b in BEREICHE:
        text = Path(f"daten/mix_suche_{b}.txt").read_text(encoding="utf-8")
        ab = 0 if runde == "warm" else 6000
        daten = {"model": modell, "max_tokens": 320, "temperature": 0,
                 "messages": [{"role": "user", "content": "Setze diesen Text ausführlich fort:\n\n" + text[ab:ab + 3000]}]}
        vor = log.stat().st_size
        r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(daten).encode(), {"Content-Type": "application/json"})
        a = json.load(urllib.request.urlopen(r, timeout=300))
        time.sleep(0.5)
        neu = log.read_bytes()[vor:].decode(errors="replace")
        if runde == "mess":
            tempo = re.findall(r"= \d+ reused \+ \d+ read in \d+ ms \(([\d.]+) tok/s\), \d+ generated in \d+ ms \(([\d.]+)", neu)[-1]
            treffer = re.findall(r"decode expert cache hit rate: ([\d.]+)%", neu)
            erg[b] = {"lesen": float(tempo[0]), "schreiben": float(tempo[1]), "treffer": float(treffer[-1]) if treffer else None, "token": a["usage"]["completion_tokens"]}
            m = a["choices"][0]["message"]
            erg[b]["probe"] = (m.get("content") or m.get("reasoning_content") or "")[:160]
erg["schreiben_mittel"] = round(4 / sum(1 / erg[b]["schreiben"] for b in BEREICHE), 1)
print(json.dumps(erg, indent=1))
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(erg, indent=1))
