"""Layer 2 of the ECG agent: the simple rule that decides which findings are clear without a language model.

For one finding, every model gives a probability. The rule answers
  "no"       when ALL models are at or below the finding's low limit
  "yes"      when ALL models are at or above its high limit
  "unclear"  otherwise (the models disagree, or one of them is in the middle)
An ECG is unclear when at least one of its 17 findings is unclear.

The two limits of each finding are set on one fold and then used unchanged on another:
  low   as high as possible while the "no" answers miss at most `max_missed` of the ECGs with the finding
  high  as low as possible while at most `max_wrong` of the "yes" answers are wrong
"""
import numpy as np

NO, UNCLEAR, YES = 0, -1, 1
MIN_YES = 5                       # fewer "yes" answers than this are too few to trust a limit


def find_limits(y: np.ndarray, probs: list[np.ndarray], max_missed: float, max_wrong: float) -> tuple[float, float]:
    """(low, high) for one finding. low = -inf or high = inf means: never answer that way on its own."""
    known = ~np.isnan(y)
    pos = y[known] == 1
    highest, lowest = np.max(probs, axis=0)[known], np.min(probs, axis=0)[known]

    allowed = int(np.floor(max_missed * pos.sum()))
    first_not_allowed = np.sort(highest[pos])[allowed] if pos.sum() > allowed else np.inf
    below = highest[highest < first_not_allowed]
    low = float(below.max()) if len(below) else -np.inf

    order = np.argsort(-lowest, kind="stable")
    n = np.arange(1, len(order) + 1)
    good = np.cumsum(pos[order]) >= (1 - max_wrong) * n - 1e-9
    last_of_tie = np.append(np.diff(lowest[order]) != 0, True)          # equal values get the same answer
    ok = np.flatnonzero(good & last_of_tie & (n >= MIN_YES))
    high = float(lowest[order][ok[-1]]) if len(ok) else np.inf
    return low, max(high, float(np.nextafter(low, np.inf)))             # never "yes" and "no" at once


def decide(probs: list[np.ndarray], low: float, high: float) -> np.ndarray:
    highest, lowest = np.max(probs, axis=0), np.min(probs, axis=0)
    return np.where(highest <= low, NO, np.where(lowest >= high, YES, UNCLEAR))


def score(y: np.ndarray, answers: np.ndarray) -> dict:
    """y and answers: (ECGs, findings). Mistakes are counted only in what the rule answered by itself."""
    missed, false_alarm = (y == 1) & (answers == NO), (y == 0) & (answers == YES)
    unclear = answers == UNCLEAR
    sent = unclear.any(axis=1)
    wrong_ecg = (missed | false_alarm).any(axis=1)
    return {"sent": sent.mean(), "disputed_per_sent": unclear[sent].sum(axis=1).mean() if sent.any() else 0.0,
            "missed": int((missed & ~sent[:, None]).sum()), "false_alarms": int((false_alarm & ~sent[:, None]).sum()),
            "answered_ecgs": int((~sent).sum()), "answered_ecgs_with_mistake": int((wrong_ecg & ~sent).sum())}
