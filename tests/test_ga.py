from collections import Counter

import numpy as np
import pytest
from test_budget import MiniBank

from quantlabor import budget as b
from quantlabor import ga


def welt(seed=0, schichten=6):
    rng = np.random.default_rng(seed)
    bank = MiniBank(np.cumsum(rng.integers(1, 9, (1 + 7 * schichten, 5)), 1) * 1000)
    bank.bytes_[0] *= 10
    bank.untergrenze[0] = 1
    bank.namen = ["token_embd.weight"] + [f"blk.{s}.{a}.weight" for s in range(schichten) for a in ga.ARTEN]
    schaden = np.sort(rng.random((len(bank.namen), 5)), 1)[:, ::-1].copy()
    return rng, bank, schaden, (bank.groesse(bank.untergrenze) + bank.groesse(np.full(len(bank.namen), 4))) // 2


@pytest.mark.parametrize("art", ["zufall", "exakt"])
def test_reparatur_liefert_immer_zulaessige_kinder(art):
    rng, bank, s, budget = welt()
    for _ in range(40):
        x = rng.integers(bank.untergrenze, 5)
        fest = rng.choice(len(x), 5, replace=False)
        y = ga.REPARATUR[art](rng, x, s, bank, budget, fest=fest)
        assert bank.groesse(y) <= budget and (y >= bank.untergrenze).all() and y.max() <= 4


def test_zufallsreparatur_haengt_nicht_und_meldet_unmoegliches():
    rng, bank, s, _ = welt()
    eng = bank.groesse(bank.untergrenze)
    voll = np.full(len(bank.namen), 4)
    y = ga.repariere_zufall(rng, voll, s, bank, eng, fest=[0, 1])
    assert np.array_equal(y, bank.untergrenze)
    z = Counter()
    with pytest.raises(ValueError):
        ga.repariere_zufall(rng, voll, s, bank, eng - 1, zaehler=z)
    assert z["rueckfall"] == 1


def test_exakt_mit_allen_genen_ist_das_additive_optimum():
    rng, bank, s, budget = welt()
    y = ga.repariere_exakt(rng, np.full(len(bank.namen), 4), s, bank, budget, anzahl=len(bank.namen))
    assert np.isclose(b.summe(s, y), b.summe(s, b.additives_optimum(s, bank, budget)))


def test_exakt_laesst_andere_gene_stehen():
    rng, bank, s, budget = welt()
    x = b.zufall(rng, bank, budget)
    y = ga.repariere_exakt(rng, x, s, bank, budget, anzahl=6)
    assert (x != y).sum() <= 6 and b.summe(s, y) <= b.summe(s, x) + 1e-9


def test_kreuzung_nimmt_nur_gene_der_eltern():
    rng, bank, *_ = welt()
    k = ga.Karte(bank.namen)
    n = len(bank.namen)
    for _ in range(30):
        assert set(ga.kreuze(rng, np.zeros(n, int), np.ones(n, int), k)) <= {0, 1}


@pytest.mark.parametrize("art", ["zufall", "exakt"])
def test_ga_findet_wechselwirkung(art):
    """Nicht additive Aufgabe: Schicht 2 und 3 schaden sich nur, wenn sie verschieden grob sind."""
    rng, bank, s, budget = welt()
    k = ga.Karte(bank.namen)
    miss = lambda x: b.summe(s, x) + 0.5 * np.abs(x[k.gen[2]] - x[k.gen[3]]).sum()
    start = b.additives_optimum(s, bank, budget)
    x, fx, verlauf, _ = ga.suche(rng, miss, start, s, bank, budget, art, messungen=300, population=20, melde=lambda t: None)
    assert fx < miss(start) and np.isclose(fx, miss(x)) and bank.groesse(x) <= budget and len(verlauf) == 300


def test_hybrid_verbessert_und_haelt_budget_und_messungen_ein():
    rng, bank, s, budget = welt()
    k, aufrufe = ga.Karte(bank.namen), []

    def miss(x):
        aufrufe.append(bank.groesse(x))
        return b.summe(s, x) + 0.5 * np.abs(x[k.gen[2]] - x[k.gen[3]]).sum()

    start = b.additives_optimum(s, bank, budget)
    x, fx, verlauf, z, chronik = ga.suche_hybrid(rng, miss, start, s, bank, budget, messungen=300, population=10, kinder=10, melde=lambda t: None)
    assert len(aufrufe) == len(verlauf) == 300 and max(aufrufe) <= budget
    assert fx < verlauf[0] and np.isclose(fx, verlauf[-1]) and np.isclose(fx, miss(x))
    bester = [c["bester"] for c in chronik]
    assert len(chronik) >= 5 and bester == sorted(bester, reverse=True) and z["kreuzung"] > 0
