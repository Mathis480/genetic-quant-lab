import numpy as np

from quantlabor.gewichte import Gewichte, entschluessle, fitness


def aufgabe(seed, n=30, k=6):
    rng = np.random.default_rng(seed)
    by = np.sort(rng.uniform(1, 10, (n, k)), 1)
    schaden = -np.sort(-rng.uniform(0, 1, (n, k)), 1)
    zeit = rng.uniform(1, 5, (n, k))
    return schaden, by, zeit, np.ones((n, k), bool)


def test_haelt_grenzen_und_ist_fast_exakt():
    from scipy.optimize import Bounds, LinearConstraint, milp
    for seed in range(5):
        s, by, z, e = aufgabe(seed)
        n, k = s.shape
        mb, mt = by.mean() * n * 0.9, z.mean() * n * 0.8
        x = entschluessle(s, by, z, e, mb, mt)
        i = np.arange(n)
        assert by[i, x].sum() <= mb and z[i, x].sum() <= mt
        A = np.vstack([np.kron(np.eye(n), np.ones(k)), by.ravel(), z.ravel()])
        r = milp(s.ravel(), integrality=np.ones(n * k), bounds=Bounds(0, 1),
                 constraints=LinearConstraint(A, np.r_[np.ones(n), 0, 0], np.r_[np.ones(n), mb, mt]))
        assert s[i, x].sum() <= r.fun * 1.1


def test_verbotene_formate_bleiben_aus():
    s, by, z, e = aufgabe(1)
    e[:, 0] = False
    assert (entschluessle(s, by, z, e, by.max() * 30, z.mean() * 30) > 0).all()


def test_nullvektor_aendert_nichts():
    g = Gewichte(["token_embd.weight", "blk.0.attn_q.weight", "blk.1.attn_q.weight"], 4)
    assert np.allclose(g.faktor(np.zeros(g.laenge)), 1)


def test_vergleichsdatei_hat_festen_wert():
    m = (np.ones((4, 3)) * 0.3, np.array([0.2, 0.1]))
    assert np.isclose(fitness(m, m), 1.5)
