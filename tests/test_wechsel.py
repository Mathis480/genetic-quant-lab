import numpy as np
import pytest
from test_ga import welt

from quantlabor import budget as b
from quantlabor import wechsel as w


def test_mischung_bestraft_den_schlechtesten_bereich():
    basis = np.ones((4, 3))
    m, alle = w.Mischung(basis, 2, 0.5), np.arange(4)
    assert np.isclose(m(basis, alle), 1.5)
    gleich, schief = basis * 0.8, basis * np.array([[0.4], [0.4], [1.2], [1.2]])
    assert np.isclose(m(gleich, alle), 0.8 * 1.5) and m(schief, alle) > m(gleich, alle)


def test_texte_wiederholen_sich_erst_wenn_der_vorrat_leer_ist():
    t = w.Texte(np.random.default_rng(0), 3, 8)
    a = np.concatenate([t.zieh(4), t.zieh(4)])
    assert sorted(a) == list(range(24))
    assert [int(i) // 8 for i in t.zieh(2)] == [0, 0, 1, 1, 2, 2]


def test_lexicase_erhaelt_spezialisten_und_meidet_unterlegene():
    rng = np.random.default_rng(0)
    tab = np.array([[0, 9, 5], [9, 0, 5], [5, 5, 5], [10, 10, 10.]])
    gewaehlt = {w.lexicase(rng, tab, np.zeros(3)) for _ in range(200)}
    assert {0, 1} <= gewaehlt and 3 not in gewaehlt


@pytest.mark.parametrize("art", ["lokal", "hybrid", "lexicase"])
def test_suche_verbessert_auch_ohne_rauschen_und_haelt_alles_ein(art):
    rng, bank, s, budget = welt()
    laut = np.random.default_rng(5).normal(0, 0.05, (4 * 8, len(bank.namen)))
    aufrufe = []

    def wahr(x):
        return b.summe(s, x) + 0.5 * np.abs(x[8:15] - x[15:22]).sum()

    def miss(x, auswahl):  # jedes Textstück hat eigene Vorlieben
        aufrufe.append((tuple(x), tuple(auswahl)))
        assert bank.groesse(x) <= budget
        f = wahr(x) * (1 + laut[auswahl] @ (x - start) / 10)
        return np.stack([f, 2 * f, f + 1], 1)

    start = b.additives_optimum(s, bank, budget)
    basis = np.stack([wahr(start) * np.array([1, 2, 1]) + np.array([0, 0, 1])] * 32)
    x, f, z, chronik = w.suche(rng, w.Texte(np.random.default_rng(1), 4, 8), miss, w.Mischung(basis, 4), start, s, bank,
                               budget, art, runden=8, je=2, population=8, kinder=8, schritte=4, endtexte=2, finalisten=3,
                               melde=lambda t: None)
    assert wahr(x) < wahr(start) and f < 1.5
    assert z["messungen"] == 8 * 24 + 6 and len(aufrufe) == len(set(aufrufe))  # nichts doppelt gemessen
    # Bei der lokalen Suche können Finalisten gleich sein, dann genügt eine Messung
    assert 8 * 24 < len(aufrufe) <= 8 * 24 + 3
    assert len({a for _, a in aufrufe}) == 9


def test_gestufte_auslese_verbessert_trotz_rauschen():
    rng, bank, s, budget = welt()
    laut = np.random.default_rng(5).normal(0, 0.05, (4 * 32, len(bank.namen)))
    menge = []

    def wahr(x):
        return b.summe(s, x) + 0.5 * np.abs(x[8:15] - x[15:22]).sum()

    def miss(x, auswahl):
        menge.append(len(auswahl))
        assert bank.groesse(x) <= budget
        f = wahr(x) * (1 + laut[auswahl] @ (x - start) / 10)
        return np.stack([f, 2 * f, f + 1], 1)

    start = b.additives_optimum(s, bank, budget)
    basis = np.stack([wahr(start) * np.array([1, 2, 1]) + np.array([0, 0, 1])] * 128)
    x, z, chronik = w.gestuft(rng, w.Texte(np.random.default_rng(1), 4, 32), miss, w.Mischung(basis, 4, fest=True), start, bank,
                              budget, generationen=10, melde=lambda t: None)
    assert wahr(x) < wahr(start) and z["treffer"] > 0
    assert sum(menge) == z["stuecke"] == 10 * (32 * 4 + 8 * 16 + 2 * 64) and len(chronik) == 10


def test_feste_mischung_vertraegt_nullen():
    basis = np.array([[1, 1, 0], [1, 1, 2.], [1, 1, 1], [1, 1, 1]])
    m = w.Mischung(basis, 2, fest=True)
    assert np.isclose(m(np.ones((2, 3)), np.array([0, 2])), 1.5)
