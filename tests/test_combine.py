import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from ecg_guardian.combine import Combiner, log_odds


def make(n, seed):
    rng = np.random.default_rng(seed)
    f, y = rng.integers(0, 4, n), (rng.random(n) < .3).astype(float)
    tool = lambda strength: 1 / (1 + np.exp(-(strength * (2 * y - 1) + rng.normal(0, 1, n))))
    return np.column_stack([tool(1.0), tool(1.0), rng.random(n)]), f, y              # two useful tools, one random


def test_combining_beats_each_tool_and_ignores_a_random_one():
    s, f, y = make(3000, 0); t, g, z = make(3000, 1)
    c = Combiner().fit(s, f, y, 4); p = c.predict(t, g)
    assert roc_auc_score(z, p) > max(roc_auc_score(z, t[:, j]) for j in range(3)) + .03
    assert abs(c.w[2]) < .1 < min(c.w[:2])


def test_probabilities_mean_what_they_say():
    s, f, y = make(4000, 2); t, g, z = make(4000, 3)
    p = Combiner().fit(s, f, y, 4).predict(t, g)
    for lo in (0, .2, .4, .6, .8):
        k = (p >= lo) & (p < lo + .2)
        assert abs(p[k].mean() - z[k].mean()) < .06


def test_a_finding_without_examples_still_gets_a_sensible_answer():
    s, f, y = make(1000, 4); keep = f != 3
    p = Combiner().fit(s[keep], f[keep], y[keep], 4).predict(s[~keep], f[~keep])
    assert log_loss(y[~keep], p) < log_loss(y[~keep], np.full((~keep).sum(), y.mean()))


def test_certain_tools_are_limited():
    assert np.isfinite(log_odds(np.array([0.0, 1.0]))).all()
