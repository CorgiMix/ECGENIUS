"""Loop 2: score a rule that Hermes proposes. A rule is one formula over an ECG's values, for one disease.

The ECGs are the unclear fold 8 cases of that disease, split by patient into two halves:
  shown  Hermes may test ideas here and sees some mistakes with the cardiologist's answer
  gate   Hermes never sees anything from here; its final rule must improve the result on these patients
A rule never replaces the probability. It is added to it with a learned weight, so a useless rule changes little.
"""
import ast
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .agent_findings import FINDINGS, label
from .combine import Combiner, log_odds
from .config import CACHE_DIR, LEADS, PROJECT_DIR, RESULTS_DIR
from .doctor import flat
from .labels import load_metadata

MODELS = ["ecgfounder", "xgboost"]
PER_LEAD = {"R": "r_amp", "S": "s_depth", "Qms": "q_ms", "Q": "q_depth", "ST": "st_mv", "T": "t_mv"}
WHOLE = ["hr", "p_cons", "irregularity", "explained", "n_early", "early_sim", "qrs_ms", "pr_ms", "axis_deg", "v1_net", "v1_late_r",
         "i_terminal", "v6_terminal", "i_initial", "v6_initial", "inf_q", "as_q", "ant_q", "r_v2v3", "sokolow", "st_min", "st_dep_n", "t_inv_n"]
VARIABLES = [*WHOLE, "age", "female", *(f"{k}_{lead}" for k in PER_LEAD for lead in LEADS)]
FUNCTIONS = {"max": lambda *a: np.maximum.reduce(np.broadcast_arrays(*a)), "min": lambda *a: np.minimum.reduce(np.broadcast_arrays(*a)),
             "abs": np.abs, "where": np.where}
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.Add, ast.Sub,
           ast.Mult, ast.Div, ast.USub, ast.Gt, ast.GtE, ast.Lt, ast.LtE)


class RuleError(ValueError):
    pass


def evaluate_rule(formula: str, table: pd.DataFrame) -> np.ndarray:
    """Only arithmetic, comparisons and max/min/abs/where on known variables. Nothing else is run."""
    if len(formula) > 400:
        raise RuleError("the formula is too long (400 characters at most)")
    try:
        tree = ast.parse(formula, mode="eval")
    except (SyntaxError, ValueError) as e:
        raise RuleError(f"not a valid formula: {e}") from None
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED) or isinstance(node, ast.BoolOp):
            raise RuleError(f"{type(node).__name__} is not allowed; use + - * / comparisons and max, min, abs, where. Multiply comparisons for 'and'.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords):
            raise RuleError(f"only these functions exist: {', '.join(FUNCTIONS)}")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise RuleError("only numbers are allowed as constants")
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS:
            names.add(node.id)
    if names - set(VARIABLES):
        raise RuleError(f"unknown variables: {sorted(names - set(VARIABLES))}")
    if not names:
        raise RuleError("the formula uses no measurement")
    with np.errstate(all="ignore"):
        try:
            v = np.asarray(eval(compile(tree, "<rule>", "eval"), {"__builtins__": {}}, {**FUNCTIONS, **{n: table[n].values for n in names}}), float)  # noqa: S307
        except Exception as e:
            raise RuleError(f"the formula could not be computed: {e}") from None
    if v.shape != (len(table),):
        raise RuleError("the formula must give one number per ECG")
    v = np.where(np.isfinite(v), v, np.nan)
    return np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0)


def auc(y, p):
    n = y.sum(); return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def nll(y, z):
    return np.logaddexp(0, z) - y * z


def load_cases(fold: int = 8) -> pd.DataFrame:
    """Every unclear finding of fold 8 (or 9, with weights from fold 8) with its values, the cardiologist's answer and 'base', the log-odds of the combined
    probability from weights that were learned on other patients."""
    db = load_metadata(); P = {m: pd.read_csv(PROJECT_DIR / f"data/{m}_probs.csv", index_col="ecg_id") for m in MODELS}
    F = pickle.loads((CACHE_DIR / f"features_agent1_fold{fold}.pkl").read_bytes()); values = {}
    for i, f in F.items():
        v = flat(f); r = {k: v.get(k, np.nan) for k in WHOLE}
        r |= {"age": min(float(db.at[i, "age"]), 90.0), "female": float(db.at[i, "sex"])}
        r |= {f"{k}_{lead}": (f["leads"][a][j] if f["leads"] is not None else np.nan) for k, a in PER_LEAD.items() for j, lead in enumerate(LEADS)}
        values[int(i)] = r
    unclear = json.loads((RESULTS_DIR / f"triage/fold{fold}.json").read_text())
    d = pd.DataFrame([{"ecg_id": int(i), "finding": f, "patient": int(db.at[int(i), "patient_id"]), "y": label(db.at[int(i), "scp_codes"], f),
                       **{m: P[m].at[int(i), f] for m in MODELS}, **values[int(i)]} for i, fs in unclear.items() for f in fs])
    d = d.dropna(subset=["y"]).reset_index(drop=True); k = d.finding.map({f: j for j, f in enumerate(FINDINGS)}).values; p = np.empty(len(d))
    if fold != 8:
        a = load_cases(8); p = Combiner().fit(a[MODELS].values, a.finding.map({f: j for j, f in enumerate(FINDINGS)}).values, a.y.values, len(FINDINGS)).predict(d[MODELS].values, k)
        return d.assign(base=log_odds(p), prob=p, shown=False)
    for tr, te in GroupKFold(10, shuffle=True, random_state=0).split(d, groups=d.patient):
        p[te] = Combiner().fit(d[MODELS].values[tr], k[tr], d.y.values[tr], len(FINDINGS)).predict(d[MODELS].values[te], k[te])
    d["base"] = log_odds(p); d["prob"] = p
    patients = np.random.default_rng(7).permutation(np.unique(d.patient)); d["shown"] = d.patient.isin(set(patients[: len(patients) // 2]))
    return d


def _fit(z, x, y):
    X = np.column_stack([z, x]); return LogisticRegression(C=1.0).fit(X, y)


def _standard(x, ref):
    return np.clip((x - ref.mean()) / (ref.std() + 1e-9), -4, 4)


def test_on_shown(d: pd.DataFrame, formula: str) -> dict:
    """Cross-validated inside the shown half: does the rule add anything to the current probability?"""
    s = d[d.shown]; x, y, z = evaluate_rule(formula, s), s.y.values, s.base.values
    if np.std(x) < 1e-9:
        raise RuleError("the formula gives the same number for every ECG")
    a, b = np.empty(len(s)), np.empty(len(s))
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(s, groups=s.patient):
        a[te] = LogisticRegression(C=1.0).fit(z[tr, None], y[tr]).decision_function(z[te, None])
        b[te] = _fit(z[tr], _standard(x[tr], x[tr]), y[tr]).decision_function(np.column_stack([z[te], _standard(x[te], x[tr])]))
    return {"auroc_now": round(auc(y, a), 3), "auroc_with_rule": round(auc(y, b), 3), "error_now": round(nll(y, a).mean(), 4), "error_with_rule": round(nll(y, b).mean(), 4),
            "rule_alone_auroc": round(max(auc(y, x), 1 - auc(y, x)), 3), "mean_when_present": round(float(x[y == 1].mean()), 3), "mean_when_absent": round(float(x[y == 0].mean()), 3)}


def gate(d: pd.DataFrame, formula: str, boots: int = 1000) -> dict:
    """Learn the weight on the shown half, measure once on the other patients. Kept only if the error drops for sure (95%)."""
    s, g = d[d.shown], d[~d.shown]; ref, x = evaluate_rule(formula, s), evaluate_rule(formula, g); y = g.y.values
    a = LogisticRegression(C=1.0).fit(s.base.values[:, None], s.y).decision_function(g.base.values[:, None])
    m = _fit(s.base.values, _standard(ref, ref), s.y); b = m.decision_function(np.column_stack([g.base, _standard(x, ref)]))
    gain = nll(y, a) - nll(y, b); _, q = np.unique(g.patient, return_inverse=True); rng = np.random.default_rng(0)
    total, count = np.bincount(q, gain), np.bincount(q); pick = rng.integers(0, len(count), (boots, len(count)))
    lo, hi = np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])
    return {"n": len(g), "present": int(y.sum()), "auroc_now": auc(y, a), "auroc_with_rule": auc(y, b), "gain": gain.mean(), "lo": lo, "hi": hi, "kept": bool(lo > 0),
            "weight": float(m.coef_[0, 1])}
