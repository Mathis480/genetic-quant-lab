"""Trefferquote, wenn nur ein Teil der Experten auf der Grafikkarte liegt. Ohne Ungleichheit wäre sie gleich dem Anteil."""
import sys

import numpy as np

z = np.load(sys.argv[1])
w, E, je = z["wahl"].astype(int), int(z["experten"]), int(z["je"])  # Stück, Schicht, Position, Platz
S, L, P, K = w.shape
zahl = np.stack([[np.bincount(w[s, l].ravel(), minlength=E) for l in range(L)] for s in range(S)])  # Stück, Schicht, Experte
bereich = np.arange(S) // je
halb = np.arange(S) % 2 == 0


def feste_wahl(lern, test, anteil):
    """Häufigste Experten über alle Schichten hinweg auf lern bestimmen, auf test auszählen."""
    n = zahl[lern].sum(0).ravel()
    oben = np.argsort(-n)[:round(anteil * len(n))]
    t = zahl[test].sum(0).ravel()
    return t[oben].sum() / t.sum()


def lru(anteil, stuecke):
    """Zuletzt benutzte Experten je Schicht behalten, Token für Token, leerer Speicher am Anfang."""
    platz, treffer = round(anteil * E), 0
    for s in stuecke:
        for l in range(L):
            zuletzt = np.full(E, -1)
            for p in range(P):
                da = np.argsort(-zuletzt, kind="stable")[:platz]
                da = da[zuletzt[da] >= 0]
                treffer += np.isin(w[s, l, p], da).sum()
                zuletzt[w[s, l, p]] = p
    return treffer / (len(stuecke) * L * P * K)


je_schicht = np.sort(zahl.sum(0), 1)[:, ::-1] / zahl.sum(0).sum(1, keepdims=True)
print(f"{E} Experten, {K} je Token. Häufigster Experte: {je_schicht[:, 0].min() * K:.0%} bis {je_schicht[:, 0].max() * K:.0%} der Token je Schicht,"
      f" seltenster höchstens {je_schicht[:, -1].max() * K:.1%}. Gleichverteilt wären {K / E:.1%}.")
print(f"{'Anteil auf GPU':>32}", *(f"{a:>6.0%}" for a in (0.125, 0.25, 0.375, 0.5, 0.75)))
anteile = (0.125, 0.25, 0.375, 0.5, 0.75)
zeile = lambda n, f: print(f"{n:>32}", *(f"{f(a):6.1%}" for a in anteile), flush=True)
zeile("fest, gemischter Text", lambda a: feste_wahl(halb, ~halb, a))
for b, n in enumerate(z["bereiche"]):
    zeile(f"fest, passend zu {n}", lambda a: feste_wahl(halb & (bereich == b), ~halb & (bereich == b), a))
    zeile(f"{n}, aus den anderen gelernt", lambda a: feste_wahl(bereich != b, bereich == b, a))
zeile("zuletzt benutzt (LRU)", lambda a: lru(a, range(0, S, 12)))
