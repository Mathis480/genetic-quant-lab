"""Beste Mischung je Gerät: kleinster vorhergesagter Schaden bei Größe <= X und Tempo >= Y, exakt gelöst.

Schaden aus den gemessenen Tabellen (addiert sich näherungsweise), Zeit je Gewicht und Format aus llama-bench.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

from quantlabor.bank import ZEHN, Bank

FORMATE = ZEHN + ("Q2_K", "Q3_K")
GERAETE = {"RTX 3060": ["gpu"], "RX 7800 XT": ["radeon_vulkan"], "Ryzen 7600X": ["cpu_t4", "cpu_t4_gegenprobe"], "Ryzen 7700X": ["ryzen7700x_t4"]}


def zutaten():
    """schaden, bytes, erlaubt je Tensor x Format, dazu Gewichte je Tensor und fester Sockel."""
    alt = Bank("modelle/rein_unsloth", ZEHN)
    s = [np.load("ergebnisse/schaden_mix.npz")["schaden"]]
    by = [alt.bytes_]
    neu = np.full((len(alt), 2), np.nan)
    for f in Path("ergebnisse").glob("teil_Q2_K-Q3_K_*.npz"):
        z = np.load(f)
        assert list(z["namen"]) == alt.namen
        neu = np.where(np.isfinite(z["schaden"]), z["schaden"], neu)
        neu_by = z["bytes"]
    erlaubt = np.hstack([np.arange(len(ZEHN)) >= alt.untergrenze[:, None], np.isfinite(neu)])
    return alt, np.hstack(s + [np.nan_to_num(neu, nan=9.0)]), np.hstack(by + [neu_by]), erlaubt


def zeit_je_gewicht(dateien, lesen=False):
    """ms je Token und Milliarde Gewichte, aus Modellen mit einem Format überall."""
    t = {}
    for d in dateien:
        for r in json.loads(Path(f"ergebnisse/tempo/{d}.json").read_text()):
            if bool(r["n_prompt"]) == lesen:
                t.setdefault(Path(r["model_filename"].replace("\\", "/")).stem, []).append(1000 / r["avg_ts"])
    return np.array([np.mean(t[f]) for f in FORMATE])


def beste(schaden, by, erlaubt, zeit, max_bytes, max_ms):
    """Multiple-Choice-Rucksack mit zwei Grenzen. None, wenn beide zusammen nicht erreichbar sind."""
    n, k = schaden.shape
    eins = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), np.arange(n * k))))
    r = milp(schaden.ravel(), integrality=np.ones(n * k), bounds=Bounds(0, erlaubt.ravel().astype(float)),
             constraints=LinearConstraint(vstack([eins, csr_matrix(by.ravel() / 1e6), csr_matrix(zeit.ravel())]),
                                          np.r_[np.ones(n), 0, 0], np.r_[np.ones(n), max_bytes / 1e6, max_ms]),
             options={"mip_rel_gap": 1e-3, "time_limit": 20})
    return None if r.x is None else r.x.reshape(n, k).argmax(1)


if __name__ == "__main__":
    bank, schaden, by, erlaubt = zutaten()
    n, anteil = np.arange(len(bank)), bank.anzahl / bank.anzahl.sum()
    zeiten = {g: anteil[:, None] * zeit_je_gewicht(d)[None] for g, d in GERAETE.items()}
    aus = {}
    for mb in (230, 270, 300, 340):
        grenze = mb * 1e6 - bank.sockel
        ohne = beste(schaden, by, erlaubt, zeiten["RTX 3060"], grenze, 1e9)
        basis = schaden[n, ohne].sum()
        print(f"\n{mb} MB, nur auf Größe optimiert: Schaden {basis:.3f}, "
              + ", ".join(f"{g} {1000 / z[n, ohne].sum():.0f} Token/s" for g, z in zeiten.items()))
        for g, z in zeiten.items():
            t0, zeile = z[n, ohne].sum(), []
            for faktor in (1.1, 1.2, 1.3, 1.5, 1.75, 2.0):
                x = beste(schaden, by, erlaubt, z, grenze, t0 / faktor)
                if x is None:
                    break
                aus[f"{mb}|{g}|{faktor}"] = x.tolist()
                zeile.append(f"{faktor:.2f}x: {schaden[n, x].sum() / basis - 1:+.0%}")
            print(f"  {g:12} Tempo -> Schaden   " + "   ".join(zeile))
        aus[f"{mb}|ohne|1"] = ohne.tolist()
        gleich = [aus.get(f"{mb}|{g}|1.2") for g in zeiten]
        if all(gleich):
            print("  gleiche Formate bei 1,2x zwischen den Geräten:", np.round(np.mean(np.array(gleich)[:, None] == np.array(gleich)[None], -1), 2).tolist())
    Path("ergebnisse/12_geraete.json").write_text(json.dumps({"formate": FORMATE, "namen": bank.namen, "mischungen": aus}))
