"""Suche mit gemischter Fitness und wechselndem Text.

Jede Runde sieht andere Textstücke. Alles, was weiterlebt, wird darauf neu gemessen, ein Glückstreffer
auf einem einzelnen Text hält sich deshalb nicht. miss(x, auswahl) liefert die Tabelle Stück x Maß.

Alle Verfahren bekommen je Runde gleich viele Messungen, dieselbe Textfolge und dieselbe Endauswahl.
"""
from collections import Counter

import numpy as np

from . import budget as b
from .ga import Karte, kreuze, mutiere, repariere_zufall, vielfalt


class Mischung:
    """Fitness = Mittel der Bereiche + lam * schlechtester Bereich.

    Je Bereich ist der Wert das Mittel der Maße, jedes geteilt durch das des Startpunkts auf demselben Text.
    Der Startpunkt selbst hat also immer den Wert 1 + lam.
    """

    def __init__(self, basis, bereiche: int, lam: float = 0.5, fest: bool = False):
        """fest: durch das Bereichsmittel über den ganzen Vorrat teilen statt durch den Wert auf demselben Text.

        Nötig bei sehr wenig Text: Dort kann der Startpunkt null Kipppunkte haben. Werte sind dann nur
        zwischen Lösungen auf demselben Text vergleichbar.
        """
        self.basis, self.bereiche, self.lam = np.asarray(basis), bereiche, lam
        if fest:
            m = self.basis.reshape(bereiche, -1, self.basis.shape[1])
            self.basis = np.broadcast_to(m.mean(1, keepdims=True), m.shape).reshape(self.basis.shape)

    def je_bereich(self, masse, auswahl) -> np.ndarray:
        def mittel(m):
            return m.reshape(self.bereiche, -1, m.shape[1]).mean(1)
        return (mittel(masse) / np.maximum(mittel(self.basis[auswahl]), 1e-9)).mean(1)

    def __call__(self, masse, auswahl) -> float:
        r = self.je_bereich(masse, auswahl)
        return float(r.mean() + self.lam * r.max())


class Texte:
    """Zieht je Bereich gleich viele Stücke. Erst wenn der Vorrat durch ist, wiederholt sich etwas."""

    def __init__(self, rng, bereiche: int, vorrat: int):
        self.rng, self.bereiche, self.vorrat = rng, bereiche, vorrat
        self.stapel = [[] for _ in range(bereiche)]

    def zieh(self, je: int) -> np.ndarray:
        aus = []
        for i, s in enumerate(self.stapel):
            if len(s) < je:
                s[:] = list(self.rng.permutation(self.vorrat))
            aus += [i * self.vorrat + s.pop() for _ in range(je)]
        return np.array(aus)


def lexicase(rng, tabelle, eps) -> int:
    """Kriterien in zufälliger Folge: jeweils bleibt nur, wer höchstens eps schlechter als der Beste ist."""
    c = np.arange(len(tabelle))
    for k in rng.permutation(tabelle.shape[1]):
        w = tabelle[c, k]
        c = c[w <= w.min() + eps[k]]
        if len(c) == 1:
            break
    return int(rng.choice(c))


def toleranz(tabelle) -> np.ndarray:
    """Je Kriterium die mittlere absolute Abweichung vom Median (Median davon)."""
    return np.median(np.abs(tabelle - np.median(tabelle, 0)), 0)


class Runde:
    """Messungen auf dem Text einer Runde, jedes Individuum höchstens einmal."""

    def __init__(self, miss, mischung, auswahl):
        self.miss, self.mischung, self.auswahl, self.bekannt = miss, mischung, auswahl, {}

    @staticmethod
    def s(x):
        return tuple(int(g) for g in x)

    def wert(self, x) -> float:
        k = self.s(x)
        if k not in self.bekannt:
            m = self.miss(x, self.auswahl)
            self.bekannt[k] = (self.mischung(m, self.auswahl), m.ravel())
        return self.bekannt[k][0]

    def tabelle(self, volk) -> np.ndarray:
        return np.array([self.bekannt[self.s(x)][1] for x in volk])

    def neu(self, erzeuge):
        for _ in range(20):
            x = erzeuge()
            if self.s(x) not in self.bekannt:
                break
        return x


def suche(rng, texte, miss, mischung, start, schaden, bank, budget, verfahren, runden=20, je=4,
          population=20, kinder=20, feilen=2, schritte=10, endtexte=4, finalisten=5, melde=print):
    """verfahren: lokal, hybrid (Auslese nach der Fitness) oder lexicase (Hybrid, Auslese nach Einzelkriterien).

    Je Runde population + kinder + feilen * schritte Messungen, am Ende finalisten auf endtexte neuen Texten.
    """
    karte, zaehler, chronik = Karte(bank.namen), Counter(), []
    pro_runde = population + kinder + feilen * schritte
    start = np.array(start)

    def tausch(x, zuege=1):
        return b.tausche(rng, x, bank, budget, zuege)

    def bergauf(r, x, anzahl):
        for _ in range(anzahl):
            y = r.neu(lambda: tausch(x))
            besser = r.wert(y) < r.wert(x)
            zaehler["lokal"] += 1
            zaehler["lokal_treffer"] += besser
            x = y if besser else x
        return x

    def runde_lokal(r, volk):
        r.wert(volk[-1])
        x = bergauf(r, volk[-1], pro_runde - 1)
        return (volk + [x])[-finalisten:], [x]

    def runde_hybrid(r, volk):
        for x in volk:
            r.wert(x)
        if verfahren == "lexicase":
            tab = r.tabelle(volk)
            eps = toleranz(tab)
            eltern = lambda: volk[lexicase(rng, tab, eps)]
        else:
            volk = sorted(volk, key=r.wert)
            eltern = lambda: volk[min(rng.integers(len(volk), size=2))]

        def gekreuzt():
            k = kreuze(rng, eltern(), eltern(), karte)
            m = mutiere(rng, k, bank, karte)
            return repariere_zufall(rng, m, schaden, bank, budget, fest=np.flatnonzero(m != k), zaehler=zaehler)

        nachwuchs = []
        for i in range(kinder):
            x = r.neu(gekreuzt if i % 2 == 0 else lambda: tausch(eltern()))
            r.wert(x)
            nachwuchs.append(x)
        gefeilt = [bergauf(r, x, schritte) for x in sorted(nachwuchs, key=r.wert)[:feilen]]
        alle = {r.s(x): x for x in volk + nachwuchs + gefeilt}
        for a, gruppe in ("kreuzung", nachwuchs[::2]), ("tausch", nachwuchs[1::2]), ("gefeilt", gefeilt):
            herkunft.update({r.s(x): a for x in gruppe if r.s(x) not in herkunft})
        alle = sorted(alle.values(), key=r.wert)
        if verfahren == "lexicase":  # Bester nach Fitness ist gesetzt, die übrigen Plätze einzeln per Lexicase
            tab = r.tabelle(alle)
            eps, rest, bleibt = toleranz(tab), np.arange(1, len(alle)), [0]
            while len(rest) and len(bleibt) < population:
                j = lexicase(rng, tab[rest], eps)
                bleibt.append(int(rest[j]))
                rest = np.delete(rest, j)
            alle = [alle[i] for i in bleibt]
        volk = alle[:population]
        for x in volk:
            zaehler["ueberlebt_" + herkunft.get(r.s(x), "start")] += 1
        return volk, volk

    herkunft = {}
    volk = [start]
    if verfahren != "lokal":
        while len({Runde.s(x) for x in volk}) < population:
            volk = list({Runde.s(x): x for x in volk + [tausch(start, int(rng.integers(1, 6)))]}.values())
    bester, gemessen = start, 0
    for n in range(runden):
        r = Runde(miss, mischung, texte.zieh(je))
        volk, stand = (runde_lokal if verfahren == "lokal" else runde_hybrid)(r, volk)
        neu_bewertet = r.bekannt[r.s(bester)][0]  # Sieger der letzten Runde auf dem Text dieser Runde
        bester = min(stand, key=r.wert)
        gemessen += len(r.bekannt)
        chronik.append({"runde": n + 1, "messungen": gemessen, "vorheriger_sieger": neu_bewertet, "sieger": r.wert(bester),
                        "median": float(np.median([r.wert(x) for x in stand])), "vielfalt": vielfalt(stand)})
        c = chronik[-1]
        melde(f"  Runde {n + 1}: letzter Sieger auf neuem Text {c['vorheriger_sieger']:.4f} -> neuer Sieger {c['sieger']:.4f}, "
              f"Median {c['median']:.4f}, Vielfalt {c['vielfalt']:.0f} Gene, {gemessen} Messungen")
    # Endauswahl: jeder Finalist zählt endtexte Messungen
    auswahl = texte.zieh(je * endtexte)
    letzte = volk[::-1] if verfahren == "lokal" else sorted(volk, key=r.wert)
    ende = Runde(miss, mischung, auswahl)
    finale = [(ende.wert(x), i) for i, x in enumerate(letzte[:finalisten])]
    f, i = min(finale)
    zaehler["messungen"] = gemessen + endtexte * len(finale)
    return letzte[i], f, zaehler, chronik


def gestuft(rng, texte, miss, mischung, start, bank, budget, generationen=50, stufen=((32, 1), (8, 4), (1, 16)), melde=print):
    """Ein Elternteil, viele Kinder, Auslese in Stufen auf immer mehr Text (nach EvoPress, arXiv 2410.14649).

    stufen: (Zahl der Kandidaten, Stücke je Bereich). In der letzten Stufe tritt das Elternteil auf frischem
    Text mit an und bleibt, wenn es nicht geschlagen wird. mischung braucht fest=True.
    """
    eltern, zaehler, chronik = np.array(start), Counter(), []
    for n in range(generationen):
        kinder = {}
        while len(kinder) < stufen[0][0]:
            y = b.tausche(rng, eltern, bank, budget)
            kinder[Runde.s(y)] = y
        kinder = list(kinder.values())
        for i, (_, je) in enumerate(stufen):
            r, letzte = Runde(miss, mischung, texte.zieh(je)), i == len(stufen) - 1
            kinder.sort(key=r.wert)
            alt = r.wert(eltern) if letzte else None
            zaehler["stuecke"] += len(r.bekannt) * len(r.auswahl)
            if not letzte:
                kinder = kinder[:stufen[i + 1][0]]
        gewinn = r.wert(kinder[0]) / alt - 1
        if gewinn < 0:
            eltern = kinder[0]
            zaehler["treffer"] += 1
        chronik.append({"generation": n + 1, "stuecke": zaehler["stuecke"], "gewinn": gewinn, "angenommen": bool(gewinn < 0)})
        if (n + 1) % 5 == 0:
            summe = np.prod([1 + c["gewinn"] for c in chronik if c["angenommen"]]) - 1
            melde(f"  Generation {n + 1}: {zaehler['treffer']} angenommen, Gewinne zusammen {summe:+.1%}, "
                  f"{zaehler['stuecke']} Stücke, {(eltern != start).sum()} Gene anders")
    return eltern, zaehler, chronik
