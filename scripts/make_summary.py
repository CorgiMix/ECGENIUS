"""One-page summary for the meeting. Every number of the main result is read from results/autonomy/ (run scripts/run_autonomy.py first).

Usage: .venv/Scripts/python.exe scripts/make_summary.py     Output: results/summary/index.html (print it as one A4 page)
"""
import base64
import html
import io
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.config import RESULTS_DIR  # noqa: E402

BLUE, INK, SOFT, LINE = "#2a78d6", "#1a1a19", "#5d5c58", "#dddcd7"; COLOR = {"Both models together": BLUE, "ECGFounder alone": "#1baf7a", "XGBoost alone": "#eda100"}
rd = lambda n: pd.read_csv(RESULTS_DIR / "autonomy" / f"{n}.csv"); p = lambda v, d=1: f"{100 * v:.{d}f}%"; rng = lambda a, b, d=1: f"{100 * a:.{d}f}–{100 * b:.{d}f}"


def png(fig) -> str:
    b = io.BytesIO(); fig.tight_layout(pad=.4); fig.savefig(b, dpi=230); plt.close(fig); return f"data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"


def style(ax, x, y):
    ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(color=LINE, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]


T, D, G, C, K = (rd(n) for n in ("limits", "diseases", "groups", "calibration", "curve")); T = T[T.system == "Both models together"].set_index("target"); g = G.set_index("who"); n = int(g.n["All ECGs"]); t2, t5 = T.loc[.02], T.loc[.05]
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
fig, ax = plt.subplots(figsize=(4.3, 2.5)); x = 100 * K.share; ax.fill_between(x, 100 * K.lo, 100 * K.hi, color=BLUE, alpha=.14, lw=0)
for s in reversed(COLOR):
    ax.plot(x, 100 * K[s], color=COLOR[s], lw=1.6, label=s)
for t, q in T.iterrows():
    ax.plot(100 * q.alone, 100 * q.wrong, "o", ms=6.5, color=BLUE, mec="white", mew=1.3, zorder=5); ax.annotate(f"{t:.0%} limit", (100 * q.alone, 100 * q.wrong), xytext=(6, -10), textcoords="offset points")
style(ax, "ECGs answered alone (%)", "of those, with a mistake (%)"); ax.set(xlim=(0, 100), ylim=(0, None)); h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left"); curve = png(fig)
z = C[C.what == "mistake per ECG"]; fig, ax = plt.subplots(figsize=(4.3, 2.95)); ax.plot([0, 100], [0, 100], color=SOFT, lw=1, ls=(0, (3, 3))); ax.plot(100 * z.stated, 100 * z.true, "o-", color=BLUE, lw=1.6, ms=6, mec="white", mew=1.1); ax.text(60, 52, "perfect", color=SOFT, ha="left", va="top"); style(ax, "chance of a mistake, as stated (%)", "ECGs that had a mistake (%)"); ax.set(xlim=(0, 100), ylim=(0, 100)); cal = png(fig)
stated = (z.n * z.stated).sum() / z.n.sum(); true = (z.n * z.true).sum() / z.n.sum(); cap = lambda s: html.escape(s[0].upper() + s[1:]).replace("myocardial infarction", "MI").replace("right bundle branch block", "right BBB").replace("left bundle branch block", "left BBB")
rows = "".join(f"<tr><td class=name>{cap(v.name)}<td>{v.have_it}<td>{v.auroc:.3f} <i>({v.auroc_lo:.3f}–{v.auroc_hi:.3f})</i><td>{v.missed}, {p(v.missed_share)} <i>({rng(v.missed_lo, v.missed_hi)})</i></tr>" for v in D.itertuples(index=False))
ages = "".join(f"<tr><td class=name>{w}<td>{p(g.alone[w], 0)}<td>{p(g.wrong[w])} <i>({rng(g.wrong_lo[w], g.wrong_hi[w])})</i></tr>" for w in ("Under 50", "50 to 75", "Over 75"))
page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ECG Guardian: one-page summary</title>
<meta name="claude:search" content="One-page project summary for a course meeting. It shows how many ECGs an automatic system can answer alone and how many mistakes it makes, with calibration, results per disease and age, what was tried with an AI agent, limits and open questions. A plain white printable memo with two charts and two tables.">
<style>@page{{size:A4;margin:9mm 11mm}}*{{box-sizing:border-box;min-width:0}}body{{margin:0 auto;max-width:1000px;padding:28px 20px 48px;background:#fff;color:{INK};color-scheme:light;font:15px/1.45 "Segoe UI",system-ui,sans-serif}}
h1{{font-size:32px;line-height:1.1;margin:0 0 6px;letter-spacing:-.01em;text-wrap:balance}}h2{{font-size:17px;line-height:1.25;margin:0 0 4px}}p{{margin:0 0 6px}}ul,ol{{margin:0;padding-left:18px}}li{{margin:0 0 3px}}i{{font-style:normal;color:{SOFT}}}.by{{color:{SOFT}}}.lead{{font-size:17px;margin:12px 0 16px}}
.two{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px 28px;margin:0 0 18px}}img{{width:100%;height:auto;display:block}}table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:3px 8px 3px 0;border-bottom:1px solid {LINE};white-space:nowrap}}th{{color:{SOFT};font-weight:500;white-space:normal;vertical-align:bottom}}.wide{{grid-template-columns:minmax(0,1.2fr) minmax(0,1fr)}}.gap{{margin-top:14px}}.scroll{{overflow-x:auto}}section{{margin:0 0 14px}}
@media(max-width:700px){{.two,.wide{{grid-template-columns:minmax(0,1fr)}}h1{{font-size:27px}}.scroll .name{{position:sticky;left:0;background:#fff;white-space:normal;width:36vw}}}}
@media print{{body{{max-width:none;padding:0;font-size:8.9pt;line-height:1.33}}h1{{font-size:18pt;margin-bottom:2px}}h2{{font-size:10.4pt;margin-bottom:2px}}.lead{{font-size:10.2pt;margin:6px 0 8px}}.two{{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px 20px;margin-bottom:9px}}.wide{{grid-template-columns:minmax(0,1.24fr) minmax(0,1fr)}}.gap{{margin-top:7px}}table{{font-size:8pt}}th,td{{padding:1.7px 6px 1.7px 0}}section{{margin-bottom:7px}}li{{margin-bottom:1.5px}}p{{margin-bottom:3px}}.scroll{{overflow:visible}}}}</style></head><body>
<h1>When can a computer read an ECG without a cardiologist?</h1><p class=by>ECG Guardian. Dan Ben-Ezra, Lauren Albandak, Melea Ohayon. Summary for the meeting with Hillel Charbit, 30 December 2026.</p>
<p class=lead><b>Our system answers {p(t2.alone, 0)} of ECGs alone, with a mistake in {p(t2.wrong)} of them</b> (95% CI {rng(t2.wrong_lo, t2.wrong_hi)}). With a looser limit it answers {p(t5.alone, 0)} alone, with a mistake in {p(t5.wrong)} ({rng(t5.wrong_lo, t5.wrong_hi)}). All other ECGs go to the cardiologist.</p>
<div class=two><div><h2>The method</h2><ul><li>PTB-XL, 17 yes/no findings per ECG. No patient is in more than one fold.</li><li>ECGFounder and XGBoost learn on folds 1–7. A logistic regression on fold 8 combines them into one calibrated probability per finding.</li><li><b>“Sure” is a number:</b> the chance that at least one of the 17 answers is wrong. The limit is set on fold 8 and checked on fold 9 ({n:,} ECGs).</li><li>The true labels play the cardiologist. CIs: 1,000 resamples of patients.</li></ul><h2 class=gap>More ECGs alone, more mistakes</h2><img alt="Share of ECGs answered alone against the share of those with a mistake, for both models together and each model alone" src="{curve}"></div>
<div><h2>The stated chance comes true</h2><p>On average the system expected a mistake in {p(stated)} of ECGs, and {p(true)} had one. The chart shows ten equal groups of ECGs, from surest to least sure.</p><p>The 5% limit came out slightly loose: {p(t5.wrong)} instead of 5%.</p><img alt="Stated chance of a mistake against the share of ECGs that had one, close to the diagonal" src="{cal}"></div></div>
<div class="two wide"><div><h2>Results differ by disease (5% limit)</h2><div class=scroll><table><tr><th class=name>Finding<th>ECGs<th>AUROC (95% CI)<th>Missed (95% CI)</tr>{rows}</table></div><p class=by>ECGs = those with the finding. Missed = has it, was answered alone, and was told no. BBB = bundle branch block.</p></div>
<div><section><h2>One limit is not equally safe at every age</h2><table><tr><th class=name>Age<th>Answered alone<th>With a mistake (95% CI)</tr>{ages}</table><p>Women and men, and ECGs with and without a noise note, show no visible difference.</p></section>
<section><h2>What the AI agent (Hermes) can and cannot do</h2><ul><li><b>Can:</b> find technical errors that we planted in ECG reports. With its self-correction loop 26 of 27, without it 20, a simple program 22. No false alarms in 13 clean reports.</li><li><b>Cannot, so far:</b> tell when the models are sure but wrong. With example pictures, lessons from its own mistakes and a checklist it was right for 9 of 18 new patients, where guessing gives 9. A second language model got 9 to 10. Over three rounds of rewriting its own skill it got 4, 6 and 4 of 8.</li></ul></section>
<section><h2>Known limits</h2><ul><li>Fold 9 was also used during development. Fold 10 is still unopened, for one final test.</li><li>Our heart axis measurement is far off in about 11% of ECGs. XGBoost learned from it and must be retrained.</li></ul></section>
<section><h2>Questions for Hillel</h2><ol><li>Lecture 7 says the final submission is 6 January. Is that still right?</li><li>Our simulated cardiologist is never wrong, so we cannot show “no more errors than the cardiologist”. May we report the mistakes at a fixed limit instead, and which limit makes sense?</li></ol></section></div></div></body></html>"""
out = RESULTS_DIR / "summary"; out.mkdir(parents=True, exist_ok=True); (out / "index.html").write_text(page, encoding="utf-8"); print(out / "index.html", len(page) // 1024, "KB")
