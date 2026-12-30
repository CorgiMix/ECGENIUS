"""Turn the scores of several tools into one probability per finding: "how close are we to the answer?"

For a finding f with tool probabilities p1, p2, ...:
    log-odds(finding) = b_f + sum over tools of (w_tool + d_f,tool) * log-odds(p_tool)
w is how much a tool is trusted in general, d_f corrects that trust for one finding, and b_f corrects a tool that
says yes too often or too rarely. d_f is pulled towards 0, so findings with few examples share what the others teach.
A tool that adds nothing gets a weight near 0. The weights are learned from ECGs with known answers.
"""
import numpy as np
from scipy.optimize import minimize

GENERAL, SPECIFIC, SHIFT = 0.5, 4.0, 0.5        # how strongly w, d and b are pulled to their starting point; fixed in advance


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.005, 0.995)                # no single tool may be "certain"
    return np.log(p / (1 - p))


class Combiner:
    def fit(self, scores: np.ndarray, finding: np.ndarray, y: np.ndarray, n_findings: int) -> "Combiner":
        """scores (cases, tools), finding (cases,) as a number, y (cases,) 0 or 1."""
        X, k = log_odds(scores), scores.shape[1]
        start = np.full(k, 1 / k)

        def split(v):
            return v[:k], v[k:k + n_findings * k].reshape(n_findings, k), v[k + n_findings * k:]

        def loss(v):
            w, d, b = split(v)
            z = (X * (w + d[finding])).sum(1) + b[finding]
            err = 1 / (1 + np.exp(-z)) - y
            gd, gb = np.zeros_like(d), np.zeros_like(b)
            np.add.at(gd, finding, err[:, None] * X); np.add.at(gb, finding, err)
            value = np.logaddexp(0, z).sum() - (y * z).sum()
            value += GENERAL * ((w - start) ** 2).sum() + SPECIFIC * (d ** 2).sum() + SHIFT * (b ** 2).sum()
            return value, np.concatenate([gd.sum(0) + 2 * GENERAL * (w - start), (gd + 2 * SPECIFIC * d).ravel(), gb + 2 * SHIFT * b])

        r = minimize(loss, np.concatenate([start, np.zeros(n_findings * (k + 1))]), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        if not r.success:
            raise RuntimeError(f"the weights did not settle: {r.message}")
        self.w, self.d, self.b = split(r.x)
        return self

    def predict(self, scores: np.ndarray, finding: np.ndarray) -> np.ndarray:
        z = (log_odds(scores) * (self.w + self.d[finding])).sum(1) + self.b[finding]
        return 1 / (1 + np.exp(-z))
