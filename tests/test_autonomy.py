import numpy as np

from ecg_guardian import autonomy as au


def test_risk_is_the_chance_of_any_mistake():
    assert np.allclose(au.risk(np.array([[.1, .9], [0, 1.]])), [1 - .9 * .9, 0])


def test_uncertain_labels_are_not_mistakes():
    assert au.mistakes(np.array([[.9, .9, .1]]), np.array([[0, np.nan, 1.]])).tolist() == [[True, False, True]]


def test_limit_keeps_the_target_and_never_splits_equal_risks():
    r, bad = np.array([.1, .2, .3, .3, .4]), np.array([0, 0, 0, 1, 1], bool)
    assert au.limit_for(r, bad, .25) == .3 and au.limit_for(r, bad, .1) == .2
    assert au.limit_for(r, np.ones(5, bool), .1) < 0                    # nothing may be answered alone


def test_curve_and_resamples():
    assert np.allclose(au.curve(np.array([.3, .1, .2, .4]), np.array([1, 0, 0, 1], bool), np.array([.5, 1])), [0, .5])
    pats = np.array([1, 1, 2, 3]); q = next(au.resamples(pats, 1)); assert (np.bincount(q, minlength=4)[0] == np.bincount(q, minlength=4)[1])
