"""Bausteine der GA. Ein Individuum ist ein Genvektor (siehe bank.FORMATE), Fitness ist die KLD.

Alle Operatoren dürfen das Budget verletzen. Erst die Reparatur macht ein Kind zulässig:
  repariere_zufall  würfelt, klappt das mehrmals nicht, übernimmt budget.repariere
  repariere_exakt   löst eine zufällige kleine Auswahl von Genen exakt, der Rest bleibt stehen
"""
from collections import Counter

import numpy as np

from . import budget as b

ARTEN = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


class Karte:
    """Ordnet Gene den Schichten und Tensorarten zu: gen[schicht, art] ist der Index im Genvektor."""

    def __init__(self, namen):
        ort = {n: i for i, n in enumerate(namen)}
        self.schichten = 1 + max(int(n.split(".")[1]) for n in namen if n.startswith("blk."))
        self.gen = np.array([[ort[f"blk.{s}.{a}.weight"] for a in ARTEN] for s in range(self.schichten)])
        self.rest = np.setdiff1d(np.arange(len(namen)), self.gen.ravel())  # Embedding


def kreuze(rng, a, c, karte) -> np.ndarray:
    """Zur Hälfte ein zusammenhängender Schichtblock, zur Hälfte ganze Tensorarten vom zweiten Elternteil."""
    kind = a.copy()
    if rng.random() < 0.5:
        von, bis = np.sort(rng.integers(0, karte.schichten + 1, 2))
        gene = karte.gen[von:bis].ravel()
    else:
        gene = karte.gen[:, rng.random(len(ARTEN)) < 0.5].ravel()
    kind[gene] = c[gene]
    for g in karte.rest:
        if rng.random() < 0.5:
            kind[g] = c[g]
    return kind


def mutiere(rng, x, bank, karte) -> np.ndarray:
    """Punktuell (1 bis 5 Gene) oder ein ganzes Muster verändern."""
    x, k = x.copy(), bank.bytes_.shape[1]
    schritt = rng.choice([-1, 1])
    art = rng.choice(["punkte", "schicht", "bahn", "kopie"], p=[0.55, 0.15, 0.15, 0.15])
    s = int(rng.integers(karte.schichten))
    if art == "punkte":
        g = rng.choice(len(x), rng.integers(1, 6), replace=False)
        x[g] += rng.choice([-1, 1], len(g))
    elif art == "schicht":  # alle Tensoren einer Schicht
        x[karte.gen[s]] += schritt
    elif art == "bahn":  # eine Tensorart über benachbarte Schichten
        x[karte.gen[s:s + int(rng.integers(3, 9)), rng.integers(len(ARTEN))]] += schritt
    else:  # Muster einer Schicht auf die Nachbarschicht übertragen
        nachbar = s + 1 if s + 1 < karte.schichten else s - 1
        x[karte.gen[nachbar]] = x[karte.gen[s]]
    return np.clip(x, bank.untergrenze, k - 1)


def repariere_zufall(rng, x, schaden, bank, budget, fest=(), versuche=5, zaehler=None) -> np.ndarray:
    """Zufällige Tensoren runter, bis es passt, dann zufällig auffüllen."""
    k = bank.bytes_.shape[1]
    frei = np.ones(len(x), bool)
    frei[np.asarray(fest, dtype=int)] = False
    for _ in range(versuche):
        y, g = np.array(x), bank.groesse(x)
        while g > budget:
            c = np.flatnonzero(frei & (y > bank.untergrenze))
            if not len(c):
                break
            i = rng.choice(c)
            g -= bank.bytes_[i, y[i]] - bank.bytes_[i, y[i] - 1]
            y[i] -= 1
        if g > budget:
            frei[:] = True  # nächster Versuch darf auch die mutierten Gene anfassen
            continue
        while True:
            c = np.flatnonzero(y < k - 1)
            c = c[bank.bytes_[c, y[c] + 1] - bank.bytes_[c, y[c]] <= budget - g]
            if not len(c):
                return y
            i = rng.choice(c)
            g += bank.bytes_[i, y[i] + 1] - bank.bytes_[i, y[i]]
            y[i] += 1
    if zaehler is not None:
        zaehler["rueckfall"] += 1
    return b.repariere(x, schaden, bank, budget)


def repariere_exakt(rng, x, schaden, bank, budget, fest=(), anzahl=20, zaehler=None) -> np.ndarray:
    """Zufällige Gene freigeben und nur diese exakt optimieren. Reicht das nicht, mehr freigeben."""
    c = rng.permutation(np.setdiff1d(np.arange(len(x)), np.asarray(fest, dtype=int)))
    reihe = np.r_[c, np.asarray(fest, dtype=int)]
    while True:
        y = b.additives_optimum(schaden, bank, budget, start=x, frei=reihe[:anzahl])
        if y is not None:
            return y
        if anzahl >= len(x):
            raise ValueError("Budget auch mit allen Genen nicht erreichbar")
        anzahl *= 2
        if zaehler is not None:
            zaehler["mehr_freigegeben"] += 1


REPARATUR = {"zufall": repariere_zufall, "exakt": repariere_exakt}


def suche(rng, miss, start, schaden, bank, budget, reparatur="exakt", messungen=400, population=40, eliten=2, turnier=3, melde=print):
    """Generationen-GA. miss(x) liefert die Fitness, bekannte Individuen werden nicht erneut gemessen."""
    karte, zaehler, bekannt, verlauf = Karte(bank.namen), Counter(), {}, []
    repariere = REPARATUR[reparatur]

    def fertig(x, vorher):
        fest = np.flatnonzero(x != vorher)
        return repariere(rng, x, schaden, bank, budget, fest=fest if len(fest) < len(x) // 4 else (), zaehler=zaehler)

    def bewerte(x):
        s = tuple(int(g) for g in x)
        if s not in bekannt:
            bekannt[s] = miss(x)
            verlauf.append(min(bekannt.values()))
        return bekannt[s]

    def nachwuchs(x, y=None):
        """Neues Individuum, das noch nicht gemessen wurde."""
        for _ in range(20):
            k = x if y is None else kreuze(rng, x, y, karte)
            k = fertig(mutiere(rng, k, bank, karte), k)
            if tuple(int(g) for g in k) not in bekannt:
                break
        return k

    volk = [np.array(start)] + [nachwuchs(start) for _ in range(population - 5)]
    volk += [b.zufall(rng, bank, budget) for _ in range(4)]
    generation = 0
    while True:
        werte = []
        for x in volk:
            if len(bekannt) >= messungen:
                break
            werte.append(bewerte(x))
        volk = volk[:len(werte)]
        ordnung = np.argsort(werte)
        melde(f"  Generation {generation}: bester {werte[ordnung[0]]:.4f}, Median {np.median(werte):.4f}, {len(bekannt)} Messungen")
        if len(bekannt) >= messungen:
            beste = min(bekannt, key=bekannt.get)
            return np.array(beste), bekannt[beste], verlauf, zaehler

        def eltern():
            return volk[min(rng.integers(len(volk), size=turnier), key=lambda i: werte[i])]

        volk = [volk[i] for i in ordnung[:eliten]] + [nachwuchs(eltern(), eltern()) for _ in range(population - eliten)]
        generation += 1


def vielfalt(volk) -> float:
    """Mittlere Zahl verschiedener Gene zwischen zwei Individuen."""
    v = np.array(volk)
    return float(np.mean([(v[i] != v[j]).sum() for i in range(len(v)) for j in range(i)])) if len(v) > 1 else 0.0


def suche_hybrid(rng, miss, start, schaden, bank, budget, messungen=1200, population=20, kinder=20, feilen=2, schritte=10, melde=print):
    """GA mit lokaler Suche (memetisch). Pro Generation:

    1. Kinder: zur Hälfte gekreuzt, mutiert und zufällig repariert, zur Hälfte ein einzelner Tauschzug.
    2. Die besten Kinder, die noch nicht zum Volk gehören, werden je einige Schritte lokal verbessert.
    3. Aus Eltern und Kindern überleben die besten, Doppelte fallen weg.
    Rückgabe wie suche(), dazu Kennzahlen je Generation.
    """
    karte, zaehler, bekannt, verlauf, chronik = Karte(bank.namen), Counter(), {}, [], []

    class Ende(Exception):
        pass

    def s(x):
        return tuple(int(g) for g in x)

    def bewerte(x):
        if s(x) not in bekannt:
            if len(bekannt) >= messungen:
                raise Ende
            bekannt[s(x)] = miss(x)
            verlauf.append(min(bekannt.values()))
        return bekannt[s(x)]

    def neu(erzeuge):
        for _ in range(20):
            x = erzeuge()
            if s(x) not in bekannt:
                break
        return x

    def feile(x):
        for _ in range(schritte):
            y = neu(lambda: b.tausche(rng, x, bank, budget))
            besser = bewerte(y) < bewerte(x)
            zaehler["feilen_treffer"] += besser
            zaehler["feilen"] += 1
            x = y if besser else x
        return x

    def eltern():
        return volk[min(rng.integers(len(volk), size=2))]  # volk ist sortiert: Turnier zu zweit

    def gekreuzt():
        k = kreuze(rng, eltern(), eltern(), karte)
        m = mutiere(rng, k, bank, karte)
        return repariere_zufall(rng, m, schaden, bank, budget, fest=np.flatnonzero(m != k), zaehler=zaehler)

    volk = [np.array(start)]
    try:
        bewerte(start)
        for _ in range(population - 1):
            volk.append(neu(lambda: b.tausche(rng, start, bank, budget, int(rng.integers(1, 6)))))
            bewerte(volk[-1])
        volk.sort(key=bewerte)
        while True:
            vorher = bewerte(volk[0])
            nachwuchs = []
            for i in range(kinder):
                kreuzung = i % 2 == 0
                x = neu(gekreuzt if kreuzung else lambda: b.tausche(rng, eltern(), bank, budget))
                art = "kreuzung" if kreuzung else "tausch"
                zaehler[art] += 1
                zaehler[art + "_rekord"] += bewerte(x) < min(vorher, *map(bewerte, nachwuchs), np.inf)
                nachwuchs.append(x)
            werte = [bewerte(x) for x in nachwuchs]
            nachwuchs += [feile(x) for x in sorted(nachwuchs, key=bewerte)[:feilen]]
            volk = [np.array(x) for x in sorted({s(x) for x in volk + nachwuchs}, key=bekannt.get)[:population]]
            stand = [bewerte(x) for x in volk]
            chronik.append({"messungen": len(bekannt), "bester": stand[0], "median": float(np.median(stand)),
                            "kinder_median": float(np.median(werte)), "kinder_streuung": float(np.std(werte)), "vielfalt": vielfalt(volk)})
            c = chronik[-1]
            melde(f"  Generation {len(chronik)}: bester {c['bester']:.4f}, Median {c['median']:.4f}, Kinder {c['kinder_median']:.4f} "
                  f"± {c['kinder_streuung']:.4f}, Vielfalt {c['vielfalt']:.0f} Gene, {len(bekannt)} Messungen")
    except Ende:
        beste = min(bekannt, key=bekannt.get)
        return np.array(beste), bekannt[beste], verlauf, zaehler, chronik
