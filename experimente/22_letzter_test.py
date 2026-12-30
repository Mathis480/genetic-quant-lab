"""Letzter Test der Suche: gleich groß wie llama.cpp, mindestens 1,3-mal so schnell auf dem Prozessor, gleich gute Antworten?

VORHER FESTGELEGT
  Vergleich:  Datei von llama.cpp mit --target-size (ziel_3.0.gguf, 229,7 MB).
  Grenzen:    höchstens gleich groß, vorhergesagt mindestens 1,35-mal so schnell (5 % Reserve).
  Auswahl:    ein einziger Kandidat aus beiden Läufen, nach der Fitness auf den Prüffragen (nicht in der Suche gesehen).
  Erfolg:     gemessen >= 1,3-mal so schnell UND im Endtest (alle 1900 Fragen) höchstens 2 Punkte weniger richtige Antworten,
              wobei der Rückstand nicht statistisch gesichert sein darf (weniger als 2 Standardfehler).
  Sonst:      Thema Bit-Verteilung wird abgeschlossen.

  python experimente/22_letzter_test.py seed ziel.json [generationen]
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path[:0] = ["src", "experimente"]
from quantlabor.aufbau import mix
from quantlabor.bank import Bank, lade_gguf
from quantlabor.fragen import Fragenmesser
from quantlabor.gewichte import Gewichte, entschluessle, fitness
from quantlabor.messung import Mehrmesser

g = importlib.import_module("12_geraete")
seed, ziel = int(sys.argv[1]), Path(sys.argv[2])
GENERATIONEN = int(sys.argv[3]) if len(sys.argv) > 3 else 16
JE, JE_PRUEF, SUCHFRAGEN = 24, 12, 1500
KINDER, ELTERN, WEITER = 24, 6, 8
STUFE1, STUFE2 = (48, 1), (160, 2)  # Fragen, Textstücke je Bereich
rng = np.random.default_rng(seed)
start_zeit = time.time()

bank = Bank("modelle/rein_unsloth", g.FORMATE, sortiert=False)
alt, schaden, by, erlaubt = g.zutaten()
assert bank.namen == alt.namen
n = np.arange(len(bank))
zeit = (bank.anzahl / bank.anzahl.sum())[:, None] * g.zeit_je_gewicht(g.GERAETE["Ryzen 7600X"])[None]
datei = Path("modelle/basis_unsloth/ziel_3.0.gguf")
llama = lade_gguf(datei)
x_llama = np.array([g.FORMATE.index(llama[m][0]) for m in bank.namen])
max_bytes, max_ms = datei.stat().st_size - bank.sockel, zeit[n, x_llama].sum() / 1.35
del alt

test = {f["frage"] for f in json.loads(Path("daten/aufgaben.json").read_text())["fragen"]}
fragen = [f for f in json.loads(Path("daten/fragen_suche.json").read_text()) if f["frage"] not in test]
fragen = [fragen[i] for i in np.random.default_rng(0).permutation(len(fragen))]  # Aufteilung für alle Läufe gleich
messer = Mehrmesser(bank, mix("suche", JE + JE_PRUEF), batch=8)
fm = Fragenmesser(messer, AutoTokenizer.from_pretrained("modelle/original"), fragen)
messer.setze_gguf(llama)
basis_text, basis_fragen = messer.masse(), fm.masse()
print(f"bereit nach {time.time() - start_zeit:.0f} s, {len(fragen)} Fragen; llama.cpp: andere Antwort {basis_fragen[:, 1].mean():.1%}", flush=True)
umsetzer = Gewichte(bank.namen, len(g.FORMATE))


def mische(w):
    return entschluessle(schaden * umsetzer.faktor(w), by, zeit, erlaubt, max_bytes, max_ms)


def bereiche(m):
    return m.reshape(4, -1, m.shape[1]).mean(1)


def miss(x, fr, tx):
    messer.setze(x)
    return messer.masse(tx), fm.masse(fr)


def wert(m, fr, tx):
    return fitness((bereiche(m[0]), m[1].mean(0)), (bereiche(basis_text[tx]), basis_fragen[fr].mean(0)))


def ziehe(stufe):
    fr = rng.choice(SUCHFRAGEN, stufe[0], replace=False)
    tx = np.concatenate([b * (JE + JE_PRUEF) + rng.choice(JE, stufe[1], replace=False) for b in range(4)])
    return fr, tx


def bewerte(volk, stufe):
    fr, tx = ziehe(stufe)
    return np.array([wert(miss(mische(w), fr, tx), fr, tx) for w in volk])


def kind(volk, streu):
    a, b = volk[rng.integers(len(volk))], volk[rng.integers(len(volk))]
    w = np.where(rng.random(len(a)) < 0.5, a, b) if rng.random() < 0.5 else a
    maske = rng.random(len(a)) < rng.choice([0.1, 0.3, 1.0])  # mal wenige, mal alle Gewichte ändern
    return w + streu * umsetzer.streuung * rng.normal(size=len(a)) * maske


volk, chronik = [np.zeros(umsetzer.laenge)], []
for gen in range(GENERATIONEN):
    t, streu = time.time(), 0.4 * 0.3 ** (gen / max(1, GENERATIONEN - 1))
    kinder = [kind(volk, streu) for _ in range(KINDER)]
    kinder = [kinder[i] for i in bewerte(kinder, STUFE1).argsort()[:WEITER]]
    alle = volk + kinder
    f = bewerte(alle, STUFE2)  # Eltern treten auf denselben neuen Fragen wieder mit an
    ordnung = f.argsort()[:ELTERN]
    volk = [alle[i] for i in ordnung]
    neu = int(sum(i >= len(f) - len(kinder) for i in ordnung))
    chronik.append({"generation": gen + 1, "bester": float(f.min()), "eltern_mittel": float(f[:len(f) - len(kinder)].mean()), "neu_im_volk": neu})
    print(f"Generation {gen + 1}: bester {f.min():.3f}, Eltern im Mittel {chronik[-1]['eltern_mittel']:.3f} (llama.cpp 1.500), {neu} neu, {time.time() - t:.0f} s", flush=True)

pr_fr = np.arange(SUCHFRAGEN, len(fragen))
pr_tx = np.concatenate([b * (JE + JE_PRUEF) + np.arange(JE, JE + JE_PRUEF) for b in range(4)])
aus = {"formate": g.FORMATE, "namen": bank.namen, "seed": seed, "chronik": chronik, "kandidaten": []}
for name, w in [("ohne Suche", np.zeros(umsetzer.laenge))] + [(f"Suche {i + 1}", w) for i, w in enumerate(volk)]:
    x = mische(w)
    m = miss(x, pr_fr, pr_tx)
    d = m[1][:, 1] - basis_fragen[pr_fr, 1]
    e = {"name": name, "gene": x.tolist(), "fitness": wert(m, pr_fr, pr_tx), "kl_text": float(m[0][:, 0].mean()), "andere_antwort": float(m[1][:, 1].mean()),
         "tempo": float(zeit[n, x_llama].sum() / zeit[n, x].sum()), "mb": float((bank.sockel + by[n, x].sum()) / 1e6)}
    aus["kandidaten"].append(e)
    print(f"{name:11} Prüffitness {e['fitness']:.3f} | KL Text {e['kl_text']:.3f} (llama.cpp {basis_text[pr_tx, 0].mean():.3f}) | andere Antwort {e['andere_antwort']:.1%} "
          f"({d.mean():+.1%} ± {d.std(ddof=1) / len(d) ** .5:.1%} gegen llama.cpp) | {e['tempo']:.2f}x | {e['mb']:.1f} MB", flush=True)
ziel.write_text(json.dumps(aus))
print(f"fertig nach {(time.time() - start_zeit) / 60:.0f} min")
