"""Expertencache im Alltag: Strata mit einem großen MoE, einmal mit und einmal ohne Cache.

Arbeitet mit einer Kopie des Profils auf einem eigenen Port. Tempo und Trefferquote stammen aus dem Engine-Protokoll.
  python experimente/21_strata_cache.py profil.json arbeitsordner ziel.json name cache startprofil(ja|nein) mtp(ja|nein)
"""
import json
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

profil, arbeit, ziel, name, cache, start, mtp = sys.argv[1:8]
arbeit = Path(arbeit)
d = json.loads(Path(profil).read_text())
args = d["args"]
args[args.index("--expert-cache") + 1] = cache
if start == "nein":
    i = args.index("--expert-profile")
    del args[i:i + 2]
if mtp == "nein":
    d["qwen4_mtp_mode"] = "off"
    d.pop("qwen4_mtp", None)
    i = args.index("--spec")
    del args[i:i + 2]
log = arbeit / f"{name}.engine.log"
log.unlink(missing_ok=True)
d["log"] = str(log)
kopie = arbeit / f"{name}.json"
kopie.touch(mode=0o600)
kopie.write_text(json.dumps(d))
bereit = arbeit / f"{name}.ready"
bereit.unlink(missing_ok=True)
aus = open(arbeit / f"{name}.konsole.log", "w")
pr = subprocess.Popen([str(Path.home() / ".local/bin/strata"), "serve", "--profile", str(kopie), "--host", "127.0.0.1", "--port", "8082",
                       "--ready-file", str(bereit), "--quiet"], stdout=aus, stderr=aus)
erg = {"cache": cache, "startprofil": start, "mtp": mtp}
try:
    t = time.time()
    while not bereit.exists():
        if pr.poll() is not None or time.time() - t > 240:
            sys.exit(f"{name}: Start fehlgeschlagen, siehe {arbeit}")
        time.sleep(0.5)
    erg["ladezeit_s"] = round(time.time() - t)
    for runde in ("warm", "mess"):
        for b in ("wiki", "deutsch", "code", "chat"):
            text = Path(f"daten/mix_suche_{b}.txt").read_text()
            ab = 0 if runde == "warm" else 6000
            daten = {"model": d["model_name"], "max_tokens": 320, "temperature": 0,
                     "messages": [{"role": "user", "content": "Setze diesen Text ausführlich fort:\n\n" + text[ab:ab + 3000]}]}
            vor = log.stat().st_size
            r = urllib.request.Request("http://127.0.0.1:8082/v1/chat/completions", json.dumps(daten).encode(),
                                       {"Content-Type": "application/json", "Authorization": "Bearer " + d["api_key"]})
            n = json.load(urllib.request.urlopen(r, timeout=300))["usage"]["completion_tokens"]
            time.sleep(0.5)
            neu = log.read_bytes()[vor:].decode(errors="replace")
            if runde == "mess":
                tempo = re.findall(r"= \d+ reused \+ \d+ read in \d+ ms \(([\d.]+) tok/s\), \d+ generated in \d+ ms \(([\d.]+)", neu)[-1]
                treffer = re.findall(r"decode expert cache hit rate: ([\d.]+)%", neu)
                erg[b] = {"lesen": float(tempo[0]), "schreiben": float(tempo[1]), "treffer": float(treffer[-1]) if treffer else None, "token": n}
    erg["schreiben_mittel"] = round(4 / sum(1 / erg[b]["schreiben"] for b in ("wiki", "deutsch", "code", "chat")), 1)
    erg["vram_mib"] = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))
finally:
    pr.send_signal(signal.SIGINT)
    pr.wait(60)
    kopie.unlink()  # enthält den API-Schlüssel
z = Path(ziel)
alles = json.loads(z.read_text()) if z.exists() else {}
alles[name] = erg
z.write_text(json.dumps(alles, indent=1))
print(name, json.dumps(erg), flush=True)
