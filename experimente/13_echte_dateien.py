"""Mischungen aus 12_geraete.py als echte GGUF bauen. Schlüssel wie "230|Ryzen 7600X|1.5".

  uv run python experimente/13_echte_dateien.py "230|ohne|1=groesse" "230|Ryzen 7600X|1.5=cpu150"
"""
import json
import subprocess
import sys
from pathlib import Path

from gguf import GGUFReader


def baue(formate: dict, name: str) -> Path:
    """formate: Tensorname -> Format."""
    ziel = Path(f"modelle/geraete/{name}.gguf")
    ziel.parent.mkdir(exist_ok=True)
    # Reguläre Ausdrücke: Punkte schützen und am Anfang verankern, sonst trifft blk.1. auch blk.11.
    typen = [w for n, f in formate.items() for w in ("--tensor-type", f"^{n.replace('.', chr(92) + '.')}$={f.lower()}")]
    lauf = subprocess.run(["third_party/llama.cpp/build/bin/llama-quantize", "--imatrix", "modelle/unsloth/imatrix_unsloth.dat",
                           "--token-embedding-type", formate["token_embd.weight"].lower(), *typen,
                           "modelle/unsloth/Qwen3-0.6B-BF16.gguf", str(ziel), "Q3_K_S", "8"], capture_output=True, text=True)
    if lauf.returncode:
        sys.exit(lauf.stdout[-800:] + lauf.stderr[-1500:])
    ist = {t.name: t.tensor_type.name for t in GGUFReader(str(ziel)).tensors}
    # K-Formate heißen im GGUF Q3_K, IQ-Formate wie bei uns
    falsch = [(n, f, ist[n]) for n, f in formate.items() if ist[n] != f]
    print(f"{name}: {ziel.stat().st_size / 1e6:.1f} MB, {len(falsch)} Tensoren im falschen Format {falsch[:3]}")
    return ziel


if __name__ == "__main__":
    d = json.loads(Path("ergebnisse/12_geraete.json").read_text())
    for auftrag in sys.argv[1:]:
        schluessel, name = auftrag.split("=")
        baue({n: d["formate"][g] for n, g in zip(d["namen"], d["mischungen"][schluessel])}, name)
