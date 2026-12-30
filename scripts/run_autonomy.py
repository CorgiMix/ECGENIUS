"""The main result: how many ECGs can the system answer alone, and with how many mistakes? Limit from group 8, checked on group 9. Group 10 is not touched.

Usage: .venv/Scripts/python.exe scripts/run_autonomy.py     Output: results/autonomy/ (curve.png, groups.png, diseases.csv, limits.csv, groups.csv, page.html)
"""
import base64
import html
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import autonomy as au  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, NAMES, label  # noqa: E402
from ecg_guardian.combine import Combiner  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

F, TARGETS, MAIN, TIMES = list(FINDINGS), (.02, .05, .10), .05, 1000
TOOLS = {"Both models together": [0, 1], "ECGFounder alone": [0], "XGBoost alone": [1]}; COLOR = dict(zip(TOOLS, ("#2a78d6", "#1baf7a", "#eda100"))); INK, SOFT, LINE = "#1a1a19", "#6b6a66", "#e3e2de"
pct = lambda v, d=1: "–" if not np.isfinite(v) else f"{100 * v:.{d}f}%"; both = lambda v, c, d=1: f"{pct(v, d)} ({pct(c[0], d)} to {pct(c[1], d)})"


def auroc(p, y):
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum(); return (rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def main():
    out = RESULTS_DIR / "autonomy"; out.mkdir(parents=True, exist_ok=True); db = load_metadata(); rd = lambda n: pd.read_csv(PROJECT_DIR / "data" / f"{n}_probs.csv", index_col=0); ef, xg = rd("ecgfounder"), rd("xgboost"); k = len(F); S, Y, pat, ids = {}, {}, {}, {}
    for g in (8, 9):
        ids[g] = [i for i in ef.index if i in xg.index and db.at[i, "strat_fold"] == g]; S[g] = np.stack([ef.loc[ids[g], F].values, xg.loc[ids[g], F].values], 2); Y[g] = np.array([[label(c, f) for f in F] for c in db.loc[ids[g], "scp_codes"]], float); pat[g] = db.loc[ids[g], "patient_id"].values
    assert not set(pat[8]) & set(pat[9])

    def fit(cols, rows):
        e, f = np.divmod(np.arange(len(rows) * k), k); y = Y[8][rows].ravel(); ok = ~np.isnan(y); return Combiner().fit(S[8][rows][:, :, cols].reshape(-1, len(cols))[ok], f[ok], y[ok], k)
    use = lambda m, cols, s: m.predict(s[:, :, cols].reshape(-1, len(cols)), np.tile(np.arange(k), len(s))).reshape(-1, k)
    P8, P9 = {}, {}
    for name, cols in TOOLS.items():
        P9[name] = use(fit(cols, np.arange(len(ids[8]))), cols, S[9]); P8[name] = np.zeros_like(Y[8])
        for tr, te in GroupKFold(5).split(Y[8], groups=pat[8]):                              # group 8 predicted for patients left out of the fit, so the limit is honest
            P8[name][te] = use(fit(cols, tr), cols, S[8][te])
    R8, R9, M8, M9 = ({n: fn(*(p[n], y) if y is not None else (p[n],)) for n in TOOLS} for fn, p, y in ((au.risk, P8, None), (au.risk, P9, None), (au.mistakes, P8, Y[8]), (au.mistakes, P9, Y[9])))
    B = list(au.resamples(pat[9], TIMES)); name = "Both models together"; r, M, y = R9[name], M9[name], Y[9]; bad = M.any(1); n = len(r)

    rows, limits = [], {}
    for tool in TOOLS:
        for t in TARGETS:
            lim = au.limit_for(R8[tool], M8[tool].any(1), t); a = R9[tool] <= lim; b = M9[tool].any(1); limits[tool, t] = lim; ci = np.array([(a[q].mean(), b[q][a[q]].mean() if a[q].any() else np.nan) for q in B]).T
            rows.append({"system": tool, "target": t, "limit": lim, "alone_group8": (R8[tool] <= lim).mean(), "alone": a.mean(), "alone_lo": au.interval(ci[0])[0], "alone_hi": au.interval(ci[0])[1], "wrong": b[a].mean() if a.any() else np.nan, "wrong_lo": au.interval(ci[1])[0], "wrong_hi": au.interval(ci[1])[1], "n_alone": int(a.sum()), "n_wrong": int(b[a].sum())})
    T = pd.DataFrame(rows); T.to_csv(out / "limits.csv", index=False)

    a = r <= limits[name, MAIN]; D = []                                                      # per disease, at the main limit
    for j, f in enumerate(F):
        ok = ~np.isnan(y[:, j]); has, no = ok & (y[:, j] == 1), ok & (y[:, j] == 0); miss, false = M[:, j] & has & a, M[:, j] & no & a
        rate = lambda num, den: (num.sum() / max(den.sum(), 1) if den.any() else np.nan, au.interval([num[q].sum() / den[q].sum() if den[q].any() else np.nan for q in B]))
        whole, whole_ci = rate(miss, has)
        if not miss.any():                                                                   # nobody missed does not mean "never": exact 95% upper bound
            whole_ci = (0., 1 - .025 ** (1 / has.sum()))
        before, before_ci = rate(M[:, j] & has, has)
        area = lambda q: auroc(P9[name][q][ok[q], j], y[q][ok[q], j]); area_ci = au.interval([area(q) for q in B])
        D.append({"finding": f, "name": NAMES[f], "auroc": area(np.arange(n)), "auroc_lo": area_ci[0], "auroc_hi": area_ci[1], "have_it": int(has.sum()), "sent": int((has & ~a).sum()), "alone_have_it": int((has & a).sum()), "missed": int(miss.sum()), "false_alarms": int(false.sum()), "alone_without": int((no & a).sum()), "missed_share": whole, "missed_lo": whole_ci[0], "missed_hi": whole_ci[1], "missed_models_only": before, "models_only_lo": before_ci[0], "models_only_hi": before_ci[1]})
    D = pd.DataFrame(D).sort_values("have_it", ascending=False); D.to_csv(out / "diseases.csv", index=False)

    p, ok = P9[name].ravel(), ~np.isnan(y.ravel()); C = []                                     # calibration: does the stated chance come true?
    for what, stated, true, edges in (("yes answers per question", p[ok], y.ravel()[ok], [0, .01, .02, .05, .1, .2, .35, .5, .65, .8, .9, 1.0001]), ("mistake per ECG", r, bad.astype(float), [*np.quantile(r, np.arange(0, 1, .1)), 1.0001])):
        at = np.digitize(stated, edges) - 1
        C += [{"what": what, "n": int((at == b).sum()), "stated": stated[at == b].mean(), "true": true[at == b].mean()} for b in range(len(edges) - 1) if (at == b).any()]
    C = pd.DataFrame(C); C.to_csv(out / "calibration.csv", index=False); z = C[C.what == "yes answers per question"]; print(C.round(3).to_string(index=False)); print(f"calibration error (ECE) per question {(z.n * (z.stated - z.true).abs()).sum() / z.n.sum():.4f}; per ECG stated {r.mean():.3f}, true {bad.mean():.3f}; answered alone at 5% stated {r[a].mean():.3f}, true {bad[a].mean():.3f}")
    m = db.loc[ids[9]]; age = m.age.values; noisy = m[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1).values; G = []
    for kind, who, z in (("Everyone", "All ECGs", np.ones(n, bool)), ("Sex", "Women", m.sex.values == 1), ("Sex", "Men", m.sex.values == 0), ("Age", "Under 50", age < 50), ("Age", "50 to 75", (age >= 50) & (age <= 75)), ("Age", "Over 75", age > 75), ("Recording", "No noise note", ~noisy), ("Recording", "Noise note", noisy)):
        q1, q2 = au.interval([a[q][z[q]].mean() for q in B]), au.interval([bad[q][z[q] & a[q]].mean() if (z[q] & a[q]).any() else np.nan for q in B])
        G.append({"kind": kind, "who": who, "n": int(z.sum()), "alone": a[z].mean(), "alone_lo": q1[0], "alone_hi": q1[1], "n_alone": int((z & a).sum()), "n_wrong": int((bad & z & a).sum()), "wrong": bad[z & a].mean(), "wrong_lo": q2[0], "wrong_hi": q2[1]})
    G = pd.DataFrame(G); G.to_csv(out / "groups.csv", index=False)

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    x = np.linspace(.05, 1, 96); fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=170); lo, hi = np.percentile([au.curve(r[q], bad[q], x) for q in B], [2.5, 97.5], axis=0); ax.fill_between(100 * x, 100 * lo, 100 * hi, color=COLOR[name], alpha=.14, lw=0)
    pd.DataFrame({"share": x, "lo": lo, "hi": hi, **{tool: au.curve(R9[tool], M9[tool].any(1), x) for tool in TOOLS}}).to_csv(out / "curve.csv", index=False)
    for tool in reversed(TOOLS):
        c = au.curve(R9[tool], M9[tool].any(1), x); ax.plot(100 * x, 100 * c, color=COLOR[tool], lw=2, label=tool); 
    for t in TARGETS:
        q = T[(T.system == name) & (T.target == t)].iloc[0]
        ax.plot(100 * q.alone, 100 * q.wrong, "o", ms=9, color=COLOR[name], mec="white", mew=2, zorder=5); ax.annotate(f"{t:.0%} limit", (100 * q.alone, 100 * q.wrong), xytext=(8, -14), textcoords="offset points", color=INK, fontsize=10)
    ax.set(xlim=(0, 100), ylim=(0, None), xlabel="ECGs the system answers alone (%)", ylabel="of those, with at least one mistake (%)"); ax.grid(axis="y", color=LINE, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(out / "curve.png"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=170, sharey=True); pos = -np.arange(len(G)) - G.kind.map({v: i for i, v in enumerate(dict.fromkeys(G.kind))}).values * .5
    for ax, col, title in zip(axes, ("alone", "wrong"), ("Answered alone (%)", "Of those, with a mistake (%)")):
        ax.axvline(100 * G[col].iloc[0], color=SOFT, lw=1, ls=(0, (3, 3))); ax.hlines(pos, 100 * G[f"{col}_lo"], 100 * G[f"{col}_hi"], color=COLOR[name], lw=2); ax.plot(100 * G[col], pos, "o", ms=8, color=COLOR[name], mec="white", mew=1.5); ax.set_title(title, loc="left", fontsize=11, color=INK); ax.set_xlim(0, None); ax.grid(axis="x", color=LINE, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    axes[0].set_yticks(pos, G.who); axes[0].tick_params(axis="y", colors=INK); fig.tight_layout(); fig.savefig(out / "groups.png"); plt.close(fig)

    e = html.escape; img = lambda f: f"<img alt='' src='data:image/png;base64,{base64.b64encode((out / f).read_bytes()).decode()}'>"; table = lambda head, body: "<div class=scroll><table><tr>" + "".join(f"<th>{h}" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}" for c in q) + "</tr>" for q in body) + "</table></div>"; q = T[(T.system == name) & (T.target == MAIN)].iloc[0]
    (out / "page.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>When may the system answer alone?</title><style>body{{background:#fff;color:{INK};font:16px/1.55 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:28px 20px 70px}}h1{{font-size:28px;margin:0 0 6px}}h2{{font-size:20px;margin:38px 0 4px}}p{{margin:4px 0 12px}}.sub{{color:{SOFT}}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 14px 7px 0;border-bottom:1px solid {LINE};vertical-align:top}}th{{color:{SOFT};font-weight:500}}.scroll{{overflow-x:auto}}</style>
<h1>When may the system answer alone?</h1><p>With a limit that allows mistakes in 5% of ECGs, it answers <b>{pct(q.alone, 0)}</b> of them alone, and <b>{pct(q.wrong)}</b> of those have at least one mistake (95% CI {pct(q.wrong_lo)} to {pct(q.wrong_hi)}). The rest go to the cardiologist.</p><p><b>Every table starts from the same {n:,} ECGs.</b> At the 5% limit, {q.n_alone:,} are answered alone ({q.n_wrong} with a mistake) and {n - q.n_alone:,} go to the cardiologist. A stricter limit means fewer ECGs answered alone, so that number changes with the limit.</p><p class=sub>Limit chosen on group 8, checked on group 9: {n:,} ECGs, 17 answers per ECG. The true label plays the cardiologist.</p>
<h2>More ECGs alone, more mistakes</h2>{img('curve.png')}<p class=sub>Line = group 9. Band = 95% CI for both models together. Dots = limits chosen on group 8.</p>
{table(["System", "Allowed", "Answered alone (95% CI)", "Of those, with a mistake (95% CI)", "ECGs with a mistake, of ECGs answered alone"], [(e(v.system), pct(v.target, 0), both(v.alone, (v.alone_lo, v.alone_hi)), both(v.wrong, (v.wrong_lo, v.wrong_hi)), f"{v.n_wrong} of {v.n_alone}") for v in T.itertuples()])}
<h2>Per disease, at the 5% limit</h2><p class=sub>"Missed" counts patients who have the disease, were answered alone, and were told no.</p>
{table(["Disease", "ECGs with this disease", "AUROC (95% CI)", "Of those, sent to the cardiologist", "Of those, missed", "Missed, share of all who have it (95% CI)", "Missed if nothing was sent to a cardiologist", "False alarms"], [(e(v.name[0].upper() + v.name[1:]), v.have_it, f"{v.auroc:.3f} ({v.auroc_lo:.3f} to {v.auroc_hi:.3f})", v.sent, v.missed, both(v.missed_share, (v.missed_lo, v.missed_hi)), pct(v.missed_models_only), v.false_alarms) for v in D.itertuples(index=False)])}
<h2>Is it equally safe for everyone?</h2>{img('groups.png')}<p class=sub>5% limit. Dashed line = all ECGs. Lines = 95% CI.</p>
{table(["Group", "ECGs in this group", "Answered alone (95% CI)", "Of those, with a mistake (95% CI)", "ECGs with a mistake, of ECGs answered alone"], [(v.who, v.n, both(v.alone, (v.alone_lo, v.alone_hi)), both(v.wrong, (v.wrong_lo, v.wrong_hi)), f"{v.n_wrong} of {v.n_alone}") for v in G.itertuples()])}</html>""", encoding="utf-8")
    show = lambda t: print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}")); print(f"group 8 {len(ids[8])}, group 9 {n} ECGs"); show(T); show(D.drop(columns=["name", "alone_without"])); show(G)
    print("total missed", D.missed.sum(), "of", D.have_it.sum(), "| models only", int((M & (y == 1)).sum()), "| false alarms alone", D.false_alarms.sum())


if __name__ == "__main__":
    main()
