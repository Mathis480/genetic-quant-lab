"""Evolution über Gewichte statt über Formate.

Ein Individuum sagt, wie viel wichtiger als gemessen jede Schicht, Tensorart, jedes Format und jeder einzelne Tensor ist.
Der Entschlüssler macht daraus die beste Mischung, die Größe und Rechenzeit einhält. Ungültige Individuen gibt es nicht.
"""
import numpy as np


def entschluessle(schaden, by, zeit, erlaubt, max_bytes, max_ms) -> np.ndarray:
    """Kleinster Schaden unter beiden Grenzen.

    Der größte Tensor (das Embedding) ist zu grob zum Einpendeln, deshalb wird jedes seiner Formate durchprobiert.
    """
    gross, n, bester = by.max(1).argmax(), np.arange(len(by)), None
    for f in np.flatnonzero(erlaubt[gross]):
        e = erlaubt.copy()
        e[gross] = np.arange(by.shape[1]) == f
        x = _pendle(schaden, by, zeit, e, max_bytes, max_ms)
        if x is not None and (bester is None or schaden[n, x].sum() < schaden[n, bester].sum()):
            bester = x
    if bester is None:
        raise ValueError("Größe und Tempo sind zusammen nicht erreichbar")
    return bester


def _pendle(schaden, by, zeit, erlaubt, max_bytes, max_ms) -> np.ndarray | None:
    """Preise für Byte und Zeit einpendeln, dann Reste auffüllen."""
    n = np.arange(len(schaden))
    s = np.where(erlaubt, schaden, np.inf)
    by_, zeit_ = by / max_bytes, zeit / max_ms

    def waehle(a, c):
        return (s + a * by_ + c * zeit_).argmin(1)

    def preis(passt, runden=22):
        """Kleinster Preis, bei dem passt(preis) gilt, auf einer logarithmischen Skala."""
        if passt(0.0):
            return 0.0
        lo, hi = -12.0, 14.0
        for _ in range(runden):
            m = (lo + hi) / 2
            lo, hi = (lo, m) if passt(np.exp(m)) else (m, hi)
        return np.exp(hi)

    def bytepreis(c):
        return preis(lambda a: by_[n, waehle(a, c)].sum() <= 1)

    c = preis(lambda c: zeit_[n, waehle(bytepreis(c), c)].sum() <= 1)
    x = waehle(bytepreis(c), c)
    if by_[n, x].sum() > 1 or zeit_[n, x].sum() > 1:
        return None
    while True:  # beste einzelne Verbesserung, die noch hineinpasst
        gewinn = s[n, x][:, None] - s
        passt = (by_ - by_[n, x][:, None] <= 1 - by_[n, x].sum()) & (zeit_ - zeit_[n, x][:, None] <= 1 - zeit_[n, x].sum())
        gewinn = np.where(passt & erlaubt, gewinn, 0)
        i, f = np.unravel_index(gewinn.argmax(), gewinn.shape)
        if gewinn[i, f] <= 1e-12:
            return x
        x[i] = f


class Gewichte:
    """Übersetzt den Suchvektor (Logarithmen) in Faktoren auf der Schadenstabelle."""

    def __init__(self, namen, formate: int):
        teile = [("embd", "embd") if n[:4] != "blk." else (n.split(".")[1], n.split(".")[2]) for n in namen]
        gruppen = [sorted({t[i] for t in teile}) for i in (0, 1)]
        self.z = np.hstack([np.array([[t[i] == g for g in gruppen[i]] for t in teile], float) for i in (0, 1)])
        self.g, self.f, self.n = self.z.shape[1], formate, len(namen)
        self.laenge = self.g + self.f + self.n
        # Einzelne Tensoren sollen weniger streuen als ganze Gruppen
        self.streuung = np.r_[np.ones(self.g + self.f), np.full(self.n, 0.5)]

    def faktor(self, w) -> np.ndarray:
        gruppe, fmt, einzeln = np.split(w, [self.g, self.g + self.f])
        return np.exp((self.z @ gruppe + einzeln)[:, None] + fmt[None])


def fitness(messung, vergleich, lam=0.5) -> float:
    """messung und vergleich: (Textmaße Bereich x Maß, Fragenmaße). Unter 1 + lam heißt: besser als die Vergleichsdatei.

    Text und Fragen zählen gleich viel, der schlechteste Teil zählt zusätzlich.
    """
    text = (messung[0] / np.maximum(vergleich[0], 1e-9)).mean(1)
    fragen = (messung[1] / np.maximum(vergleich[1], 1e-9)).mean()
    return float((text.mean() + fragen) / 2 + lam * max(text.max(), fragen))
