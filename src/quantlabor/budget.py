"""Alles rund um die Bytes: exaktes Optimum des additiven Modells, Reparatur, Nachbarschaft.

schaden[i, f] ist die KLD, wenn nur Tensor i in Format f vorliegt.
"""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


def summe(schaden, x) -> float:
    """Vorhersage des additiven Modells."""
    return float(schaden[np.arange(len(x)), x].sum())


def additives_optimum(schaden, bank, budget: int, start=None, frei=None) -> np.ndarray | None:
    """Multiple-Choice-Rucksack, exakt gelöst: beste Lösung, falls sich Schäden addieren.

    Mit start und frei werden nur die Gene in frei optimiert, alle anderen bleiben wie in start.
    Das Ergebnis ist dann None, wenn das Budget so nicht erreichbar ist.
    """
    if frei is not None:
        frei, x = np.sort(np.asarray(frei, dtype=int)), np.array(start)
        fest = np.setdiff1d(np.arange(len(x)), frei)
        teil = SimpleNamespace(bytes_=bank.bytes_[frei], untergrenze=bank.untergrenze[frei],
                               sockel=bank.sockel + int(bank.bytes_[fest, x[fest]].sum()))
        if teil.sockel + teil.bytes_[np.arange(len(frei)), teil.untergrenze].sum() > budget:
            return None
        x[frei] = additives_optimum(schaden[frei], teil, budget)
        return x
    n, k = schaden.shape
    genau_eins = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), np.arange(n * k))))
    groesse = csr_matrix(bank.bytes_.ravel() / 1e6)
    frei = (budget - bank.sockel) / 1e6
    erlaubt = np.arange(k) >= bank.untergrenze[:, None]
    erg = milp(schaden.ravel(), integrality=np.ones(n * k), bounds=Bounds(0, erlaubt.ravel().astype(float)),
               constraints=LinearConstraint(vstack([genau_eins, groesse]), np.r_[np.ones(n), 0], np.r_[np.ones(n), frei]))
    if erg.x is None:
        raise ValueError(f"Budget {budget} nicht erreichbar: {erg.message}")
    return erg.x.reshape(n, k).argmax(1)


def repariere(x, schaden, bank, budget: int, fest=()) -> np.ndarray:
    """Zu groß: dort abstufen, wo es pro Byte am wenigsten schadet. Danach freie Bytes auffüllen."""
    x = np.array(x)
    beweglich = np.setdiff1d(np.arange(len(x)), np.asarray(fest, dtype=int))
    by, k = bank.bytes_, schaden.shape[1]
    while bank.groesse(x) > budget:
        c = beweglich[x[beweglich] > bank.untergrenze[beweglich]]
        if not len(c):
            raise ValueError("Budget mit den festen Tensoren nicht erreichbar")
        preis = (schaden[c, x[c] - 1] - schaden[c, x[c]]) / (by[c, x[c]] - by[c, x[c] - 1])
        x[c[preis.argmin()]] -= 1
    while True:
        c = beweglich[x[beweglich] < k - 1]
        mehr = by[c, x[c] + 1] - by[c, x[c]]
        passt = mehr <= budget - bank.groesse(x)
        c, mehr = c[passt], mehr[passt]
        if not len(c):
            return x
        x[c[((schaden[c, x[c]] - schaden[c, x[c] + 1]) / mehr).argmax()]] += 1


def zufall(rng, bank, budget: int) -> np.ndarray:
    """Zufällige Mischung knapp unter dem Budget, ohne jedes Vorwissen."""
    n, k = bank.bytes_.shape
    x = rng.integers(bank.untergrenze, k)
    while bank.groesse(x) > budget:
        x[rng.choice(np.flatnonzero(x > bank.untergrenze))] -= 1
    while True:
        c = np.flatnonzero(x < k - 1)
        c = c[bank.bytes_[c, x[c] + 1] - bank.bytes_[c, x[c]] <= budget - bank.groesse(x)]
        if not len(c):
            return x
        x[rng.choice(c)] += 1


def tausche(rng, x, bank, budget: int, zuege: int = 1) -> np.ndarray:
    """Größenneutraler Zufallszug: ein Tensor hoch, zufällige andere runter, bis es wieder passt."""
    x = np.array(x)
    n, k = bank.bytes_.shape
    for _ in range(zuege):
        # Reihum probieren: das große Embedding lässt sich bei engem Budget nicht immer ausgleichen
        for hoch in rng.permutation(np.flatnonzero(x < k - 1)):
            y = x.copy()
            y[hoch] += 1
            while bank.groesse(y) > budget:
                c = np.flatnonzero((y > bank.untergrenze) & (np.arange(n) != hoch))
                if not len(c):
                    break
                y[rng.choice(c)] -= 1
            else:
                x = y
                break
    return x
