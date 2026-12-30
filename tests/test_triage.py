import numpy as np
import pytest

from ecg_guardian.triage import NO, UNCLEAR, YES, decide, find_limits, score


def test_models_must_agree():
    a, b = np.array([.01, .95, .01, .5, .95]), np.array([.02, .90, .90, .5, .4])
    assert list(decide([a, b], .1, .8)) == [NO, YES, UNCLEAR, UNCLEAR, UNCLEAR]


def test_limits_keep_their_promise_on_the_data_they_were_set_on():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < .08).astype(float)
    probs = [1 / (1 + np.exp(-(3 * y - 3 + rng.normal(0, 1, 4000)))) for _ in range(2)]
    for max_missed, max_wrong in ((.02, .05), (.05, .10), (.10, .20)):
        got = decide(probs, *find_limits(y, probs, max_missed, max_wrong))
        assert ((got == NO) & (y == 1)).sum() <= max_missed * (y == 1).sum()
        assert ((got == YES) & (y == 0)).sum() <= max_wrong * (got == YES).sum() + 1e-9
        assert (got == YES).sum() >= 5 and (got == NO).sum() > 0


def test_perfect_and_useless_models():
    y = np.array([0.] * 90 + [1.] * 10)
    assert (decide([y], *find_limits(y, [y], .05, .1)) == y).all()          # perfect: nothing is unclear
    flat = np.full(100, .1)
    assert (decide([flat], *find_limits(y, [flat], .05, .1)) == UNCLEAR).all()


def test_uncertain_labels_are_ignored():
    y, p = np.array([0.] * 50 + [1.] * 10 + [np.nan] * 5), np.r_[np.linspace(0, .3, 50), np.linspace(.6, .9, 10), np.full(5, .99)]
    known = ~np.isnan(y)
    assert find_limits(y, [p], .05, .1) == find_limits(y[known], [p[known]], .05, .1)


def test_score_counts_whole_ecgs():
    y = np.array([[1., 0], [0, 0], [1, 0], [np.nan, 0]])
    got = np.array([[NO, NO], [YES, UNCLEAR], [YES, NO], [YES, NO]])
    s = score(y, got)
    assert s["sent"] == .25 and s["answered_ecgs"] == 3
    assert (s["missed"], s["false_alarms"], s["answered_ecgs_with_mistake"]) == (1, 0, 1)   # the sent ECG is not a mistake


@pytest.mark.parametrize("limits", [(-np.inf, np.inf)])
def test_no_limits_means_everything_is_unclear(limits):
    assert (decide([np.array([0., .5, 1.])], *limits) == UNCLEAR).all()
