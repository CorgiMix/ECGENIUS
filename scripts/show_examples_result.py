"""One page: did example pictures help? Per finding, before and after, on the same pairs. Free, reads saved answers.
Usage: .venv/Scripts/python.exe scripts/show_examples_result.py     Output: results/second_look_examples/results.html"""
import base64
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import examples as ex  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, NAMES  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402

old, new = RESULTS_DIR / "second_look", RESULTS_DIR / "second_look_examples"; esc = html.escape
name = lambda f: NAMES[f].split(" (")[0].replace("myocardial infarction", "infarction").replace("ventricular extra beats", "extra beats, ventricular").replace("atrial extra beats", "extra beats, atrial")

cap = lambda t: t[0].upper() + t[1:]


def wins(d, col):
    t = d.pivot_table(index="pair", columns="wrong", values=col).dropna(); f = d.drop_duplicates("pair").set_index("pair").finding
    return pd.DataFrame({"finding": f.loc[t.index], "win": np.where(t[True] > t[False], 1., np.where(t[True] == t[False], .5, 0.))}, index=t.index)


def both(a, b):
    k = a.index.intersection(b.index); return a.loc[k], b.loc[k]


H0, H1 = (pd.DataFrame(json.loads((p / "hermes.json").read_text(encoding="utf-8"))) for p in (old, new)); D0, D1 = pd.read_csv(old / "decision2.csv"), pd.read_csv(new / "decision2.csv")
h0, h1 = both(wins(H0, "chance"), wins(H1, "chance")); d0, d1 = both(wins(D0, "d2_picture"), wins(D1, "d2_examples")); rng = np.random.default_rng(0)
ci = lambda w: np.percentile([w[rng.integers(0, len(w), len(w))].mean() for _ in range(4000)], [2.5, 97.5])
W, L = 860, 250; X = lambda v: L + v * (W - L - 130); num = lambda v: f"{v:g}"


def axis(h, label=True):
    s = "".join(f'<line x1="{X(v)}" x2="{X(v)}" y1="16" y2="{h - 22}" class="{"mid" if v == .5 else "grid"}"/><text x="{X(v)}" y="{h - 6}" class="tick" text-anchor="middle">{v:.0%}</text>' for v in (0, .25, .5, .75, 1))
    return s + f'<text x="{X(.5)}" y="10" class="tick" text-anchor="middle">guessing</text>'


def overall():
    rows = [("Decision 2, without examples", d0, 0), ("Decision 2, with examples", d1, 1), ("Hermes, without examples", h0, 0), ("Hermes, with examples", h1, 1)]; s, hgt = "", 46 + 38 * 4
    for i, (n, w, after) in enumerate(rows):
        y, m, (a, b) = 40 + 38 * i, w.win.mean(), ci(w.win.values)
        s += f'<g><title>{n}: {num(w.win.sum())} of {len(w)} pairs, {m:.0%}, 95% CI {a:.0%}-{b:.0%}</title><rect x="0" y="{y - 18}" width="{W}" height="36" fill="transparent"/><text x="{L - 14}" y="{y + 5}" class="name" text-anchor="end">{n}</text><line x1="{X(a)}" x2="{X(b)}" y1="{y}" y2="{y}" class="ci{after}"/><circle cx="{X(m)}" cy="{y}" r="6" class="p{after}"/><text x="{W - 112}" y="{y + 5}" class="val">{m:.0%} ({num(w.win.sum())}/{len(w)})</text></g>'
    return f'<svg viewBox="0 0 {W} {hgt}" role="img" aria-label="Pairs picked right, overall">{axis(hgt)}{s}</svg>'


def per_finding(a, b):
    t = pd.DataFrame({"n": a.groupby("finding").win.count(), "a": a.groupby("finding").win.sum(), "b": b.groupby("finding").win.sum()}); t = t.loc[sorted(t.index, key=lambda f: (-t.n[f], F.index(f)))]; s, hgt = "", 46 + 28 * len(t)
    for i, (f, r) in enumerate(t.iterrows()):
        y, p, q = 36 + 28 * i, r.a / r.n, r.b / r.n
        s += f'<g><title>{cap(name(f))}: {num(r.a)} of {num(r.n)} without examples, {num(r.b)} of {num(r.n)} with examples</title><rect x="0" y="{y - 14}" width="{W}" height="28" fill="transparent"/><text x="{L - 14}" y="{y + 5}" class="name" text-anchor="end">{cap(name(f))}</text><line x1="{X(p)}" x2="{X(q)}" y1="{y}" y2="{y}" class="link"/><circle cx="{X(p)}" cy="{y}" r="7" class="p0"/><circle cx="{X(q)}" cy="{y}" r="5" class="p1"/><text x="{W - 112}" y="{y + 5}" class="val">{num(r.a)} → {num(r.b)} of {num(r.n)}</text></g>'
    return f'<svg viewBox="0 0 {W} {hgt}" role="img" aria-label="Pairs picked right per disease">{axis(hgt)}{s}</svg>'


F = list(FINDINGS); key = '<p class="key"><span class="dot0"></span> without examples <span class="dot1"></span> with examples</p>'
keep0 = H0[H0.pair.isin(h1.index)]; keep1 = H1[H1.pair.isin(h1.index)]
stops = [("Decision 2", D0.send_picture[D0.wrong].sum(), D0.send_picture[~D0.wrong].sum(), D1.send[D1.wrong].sum(), D1.send[~D1.wrong].sum(), len(d1)), ("Hermes", *(int(z.send[m].sum()) for z in (keep0, keep1) for m in (z.wrong, ~z.wrong)), len(h1))]
table = "".join(f"<tr><td>{n}</td><td>{a} of {k}</td><td>{c} of {k}</td><td>{b} of {k}</td><td>{e} of {k}</td></tr>" for n, a, b, c, e, k in stops)
case1 = H1[(H1.finding == "imi") & (H1.ecg_id == 4333)].iloc[0]; case0 = H0[(H0.finding == "imi") & (H0.ecg_id == 4333)].iloc[0]; img = lambda b: f'<img src="data:image/png;base64,{base64.b64encode(b).decode()}" alt="ECG">'
pics = ex.example_pictures("imi"); me = ex.sheet([("This patient", load_hi(load_metadata().loc[[4333]])[0])], "imi"); done = len(h1) == H0.pair.nunique()
page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Did the example pictures help?</title><style>
:root{{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--mid:#8a8a8a;--s:#257de0;--card:#f6f6f6}}@media(prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--mid:#8a8a8a;--s:#338ced;--card:#242424}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:28px 20px 60px}}h1{{font-size:28px;margin:0 0 4px}}h2{{font-size:20px;margin:40px 0 4px}}p{{margin:6px 0 12px}}.sub{{color:var(--ink2)}}svg{{width:100%;height:auto;display:block}}
.name,.val{{font-size:14px;fill:var(--ink)}}.val{{font-variant-numeric:tabular-nums}}.tick{{font-size:12px;fill:var(--ink2)}}.grid{{stroke:var(--grid)}}.mid{{stroke:var(--mid);stroke-dasharray:4 4}}.link{{stroke:var(--mid);stroke-width:2}}.p0{{fill:var(--bg);stroke:var(--ink2);stroke-width:2}}.p1{{fill:var(--s);stroke:var(--bg);stroke-width:1.5}}.ci0,.ci1{{stroke-width:2;stroke:var(--ink2)}}.ci1{{stroke:var(--s)}}g:hover .name{{font-weight:600}}
.key span{{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 12px;border:2px solid var(--ink2)}}.key .dot1{{background:var(--s);border-color:var(--s)}}.key span:first-child{{margin-left:0}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums}}th{{font-weight:600}}
img{{width:100%;background:#fff;border-radius:6px;margin:4px 0 10px;display:block}}.says{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}}.says>div{{background:var(--card);border-radius:8px;padding:12px 16px}}.big{{font-size:22px;font-weight:600}}.scroll{{overflow-x:auto}}</style>
<h1>Did the example pictures help?</h1><p class="sub">{'All results are in.' if done else f'Final. Hermes finished {len(h1)} of {H0.pair.nunique()} pairs before the cost limit; the others are left out on both sides.'} Every pair has one wrong and one correct answer that the models were equally sure about. The checker should be more suspicious of the wrong one.</p>
<h2>Overall: how often each checker picked the wrong answer</h2><p class="sub">Dot = result, line = 95% confidence interval.</p>{key}{overall()}
<h2>Decision 2, per disease</h2><p class="sub">{len(d1)} pairs. Few pairs per disease, so small moves can be chance.</p>{key}{per_finding(d0, d1)}
<h2>Hermes, per disease</h2><p class="sub">{len(h1)} pairs. With 1 to 5 pairs per disease, one patient can move a dot a long way.</p>{key}{per_finding(h0, h1)}
<h2>What they would send to the cardiologist</h2><div class="scroll"><table><tr><th></th><th>Wrong answers stopped, without examples</th><th>With examples</th><th>Correct answers held back, without examples</th><th>With examples</th></tr>{table}</table></div>
<h2>What Hermes saw: one real case</h2><p>The models said: <b>no old inferior infarction</b>. That was <b>wrong</b>, so Hermes should be suspicious. Here are two of the eight examples, then the patient.</p>{img(pics[1][1])}{img(pics[6][1])}{img(me)}
<div class="says"><div><p class="sub">Without examples</p><p class="big">{case0.chance:.0f}% chance the models are wrong</p><p>{esc(case0.reason)}</p></div><div><p class="sub">With examples</p><p class="big">{case1.chance:.0f}% chance the models are wrong</p><p>{esc(case1.reason)}</p></div></div></html>"""
(new / "results.html").write_text(page, encoding="utf-8")
for n, a, b in (("Decision 2", d0, d1), ("Hermes", h0, h1)):
    print(n, f"{len(a)} pairs: {a.win.mean():.0%} -> {b.win.mean():.0%}, difference 95% CI", np.percentile([(b.win.values - a.win.values)[rng.integers(0, len(a), len(a))].mean() for _ in range(4000)], [2.5, 97.5]).round(2)); print(pd.DataFrame({"n": a.groupby("finding").win.count(), "before": a.groupby("finding").win.sum(), "after": b.groupby("finding").win.sum()}).T.to_string())
print(stops)
