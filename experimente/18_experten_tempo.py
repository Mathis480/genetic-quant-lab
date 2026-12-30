"""Echtes Tempo bei begrenztem Grafikspeicher: ganze Schichten auslagern oder Experten im Cache halten?

Startet llama-server je Einstellung und misst die Schreibgeschwindigkeit auf Texten aus vier Bereichen.
  python experimente/18_experten_tempo.py modell.gguf ziel.json [--nur name ...] [--anteile 25 50]
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BEREICHE = ("wiki", "deutsch", "code", "chat")
SERVER = "third_party/llama.cpp/build-cuda/bin/llama-server"
SCHICHTEN = 16

p = argparse.ArgumentParser()
p.add_argument("modell")
p.add_argument("ziel")
p.add_argument("--nur", nargs="*")
p.add_argument("--anteile", type=int, nargs="*", default=[25, 50])
p.add_argument("--experten-mib", type=int, required=True, help="Größe aller Experten in MiB")
p.add_argument("--n", type=int, default=256)
p.add_argument("--faeden", type=int, default=6)
a = p.parse_args()

laeufe = {"alles_gpu": [], "alles_cpu": ["-cmoe"]}
for q in a.anteile:
    mib = a.experten_mib * q // 100
    laeufe[f"schichten_{q}"] = ["-ncmoe", str(SCHICHTEN - SCHICHTEN * q // 100)]
    for s in (0, 0.5, 0.95):
        laeufe[f"cache_{q}_cpu{int(s * 100)}"] = ["-cmoe", "-lm", "none", "--moe-cache-mib", str(mib), "--moe-cache-cpu-share", str(s)]


def hole(port, pfad, daten=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{pfad}", json.dumps(daten).encode() if daten else None,
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


def speicher():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))


def lauf(extra):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    vorher = speicher()
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    pr = subprocess.Popen([SERVER, "-m", a.modell, "-ngl", "99", "-c", "2048", "-np", "1", "-t", str(a.faeden), "--port", str(port),
                           "--no-webui", "--cache-ram", "0", *extra], stdout=log, stderr=log, env=os.environ)
    try:
        for _ in range(240):
            try:
                hole(port, "/health")
                break
            except OSError:
                if pr.poll() is not None:
                    raise RuntimeError(Path(log.name).read_text()[-1500:])
                time.sleep(0.5)
        erg = {"args": extra}
        for runde in ("warm", "mess"):  # erste Runde füllt den Cache, nur die zweite zählt
            for b in BEREICHE:
                text = Path(f"daten/mix_suche_{b}.txt").read_text()
                start = 0 if runde == "warm" else 3000
                r = hole(port, "/completion", {"prompt": text[start:start + 1500], "n_predict": a.n, "temperature": 0,
                                               "ignore_eos": True, "cache_prompt": False})
                if runde == "mess":
                    erg[b] = round(r["timings"]["predicted_per_second"], 1)
                    erg.setdefault("lesen", []).append(round(r["timings"]["prompt_per_second"]))
        erg["mittel"] = round(len(BEREICHE) / sum(1 / erg[b] for b in BEREICHE), 1)
        erg["vram_mib"] = speicher() - vorher
        return erg
    finally:
        pr.send_signal(signal.SIGINT)
        pr.wait(30)


ziel = Path(a.ziel)
alles = json.loads(ziel.read_text()) if ziel.exists() else {}
for name, extra in laeufe.items():
    if a.nur and name not in a.nur:
        continue
    t = time.time()
    try:
        alles[name] = lauf(extra)
    except Exception as e:  # noqa: BLE001 - ein fehlgeschlagener Lauf soll die anderen nicht aufhalten
        print(name, "FEHLER", str(e)[-1500:], file=sys.stderr, flush=True)
        continue
    print(f"{name:18s}", {k: v for k, v in alles[name].items() if k != "args"}, f"{time.time() - t:.0f} s", flush=True)
    ziel.write_text(json.dumps(alles, indent=1))
