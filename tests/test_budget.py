import itertools

import numpy as np

from quantlabor import budget as b


class MiniBank:
    sockel = 100

    def __init__(self, bytes_, untergrenze=0):
        self.bytes_ = bytes_
        self.untergrenze = np.zeros(len(bytes_), int) + untergrenze

    def groesse(self, x):
        return self.sockel + int(self.bytes_[np.arange(len(x)), x].sum())


def beispiel(seed):
    rng = np.random.default_rng(seed)
    bank = MiniBank(np.cumsum(rng.integers(1, 9, (5, 4)), 1) * 1000)
    schaden = np.sort(rng.random((5, 4)), 1)[:, ::-1].copy()
    lo, hi = bank.groesse(np.zeros(5, int)), bank.groesse(np.full(5, 3))
    return rng, bank, schaden, (lo + hi) // 2


def test_optimum_gegen_vollstaendige_suche():
    for seed in range(20):
        _, bank, s, budget = beispiel(seed)
        x = b.additives_optimum(s, bank, budget)
        bestes = min(b.summe(s, np.array(y)) for y in itertools.product(range(4), repeat=5) if bank.groesse(np.array(y)) <= budget)
        assert bank.groesse(x) <= budget
        assert np.isclose(b.summe(s, x), bestes)


def test_budget_wird_eingehalten():
    for seed in range(50):
        rng, bank, s, budget = beispiel(seed)
        z = b.zufall(rng, bank, budget)
        for x in (z, b.tausche(rng, z, bank, budget, 3), b.repariere(np.full(5, 3), s, bank, budget)):
            assert bank.groesse(x) <= budget
            assert x.min() >= 0 and x.max() <= 3


def test_reparatur_laesst_feste_gene_stehen():
    _, bank, s, budget = beispiel(1)
    assert b.repariere(np.full(5, 3), s, bank, budget, fest=[2])[2] == 3


def test_tausch_wenn_ein_tensor_nicht_ausgleichbar_ist():
    # Tensor 0 ist so groß, dass die anderen sein Hochstufen nie bezahlen können
    bank = MiniBank(np.array([[1000, 2000], [10, 20], [10, 20], [10, 20]]))
    for seed in range(20):
        x = np.array([0, 1, 0, 0])
        y = b.tausche(np.random.default_rng(seed), x, bank, bank.groesse(x))
        assert y[0] == 0 and bank.groesse(y) <= bank.groesse(x)
        assert not np.array_equal(x, y)


def test_untergrenze_gilt_ueberall():
    for seed in range(20):
        rng, bank, s, budget = beispiel(seed)
        bank.untergrenze = np.array([1, 0, 0, 0, 0])
        z = b.zufall(rng, bank, budget)
        for x in (z, b.tausche(rng, z, bank, budget, 5), b.repariere(np.full(5, 3), s, bank, budget), b.additives_optimum(s, bank, budget)):
            assert x[0] >= 1 and bank.groesse(x) <= budget
