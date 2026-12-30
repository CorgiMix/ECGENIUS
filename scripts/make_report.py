"""What we did so far, with an answer to each of Hillel's points and a check against the submission list of lecture 7.

Usage: .venv/Scripts/python.exe scripts/make_report.py     Output: results/summary/report.html (print it to PDF). Main numbers come from results/autonomy/.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_summary as ms  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402

p, rng, t2, t5, n = ms.p, ms.rng, ms.t2, ms.t5, ms.n; M = pd.read_csv(RESULTS_DIR / "autonomy" / "models.csv"); all_wrong = round(ms.true * n); D = ms.D.set_index("finding")
table = lambda head, rows, c="": f"<table class='{c}'><thead><tr>" + "".join(f"<th>{h}" for h in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}" for c in r) + "</tr>" for r in rows) + "</tbody></table>"
flow = lambda alone, wrong: f"<div class=flow><div class=bar><span class=ok style='width:{100 * (alone - wrong) / n:.2f}%'></span><span class=bad style='width:{max(100 * wrong / n, .7):.2f}%'></span><span class=sent style='flex:1'></span></div><p><b>{alone - wrong}</b> alone and correct, <b class=red>{wrong}</b> alone with a mistake, <b>{n - alone:,}</b> to the cardiologist</p></div>"
ci = lambda k: f"{M[k].mean():.3f}"
HERMES = [("Learn written rules (skills) for the decision model", "Three designs, tested on fold 9", "Looked good on the learning patients, failed on new ones"),
          ("Find technical errors in a report", "40 ECGs, 27 with an error, most planted by us", "<b>Worked:</b> 26 of 27 with the self-correction loop, 20 without it, 22 with a simple program. No false alarm in 13 clean reports"),
          ("Tell when the models are sure but wrong", "30 pairs: one wrong and one right answer, equally sure", "Picked the wrong one in 70% of pairs (95% CI 55–83, guessing 50), but also held back 20 of 30 right answers"),
          ("The same, with 8 example pictures per disease", "26 of these pairs", "65% without pictures, 75% with them. Difference −10 to +29 points, so not proven"),
          ("Learn lessons from its own mistakes", "18 learning patients, then 18 new ones", "9 of 18 right before, 10 of 18 on new patients"),
          ("A checklist that forces it to use its skill and lessons", "The same 18 new patients", "9 of 18 with skill and lessons, 9 of 18 without"),
          ("Rewrite its own skill, 3 rounds", "8 new patients per round", "4, 6 and 4 of 8 on new patients, but 7 and 8 of 8 on patients it had learned from"),
          ("Another language model (GPT-6.2 Sol)", "The same 18 new patients", "9 to 10 of 18. It missed the same 3 mistakes as Gemini")]
page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ECG Guardian: what we did and what we found</title><style>
@page{{size:A4;margin:12mm 15mm 11mm}}*{{box-sizing:border-box;min-width:0}}body{{margin:0 auto;max-width:860px;padding:32px 20px 60px;background:#fff;color:{ms.INK};color-scheme:light;font:16px/1.5 "Segoe UI",system-ui,sans-serif}}h1{{font-size:34px;line-height:1.1;margin:0 0 6px;letter-spacing:-.01em}}h2{{font-size:23px;line-height:1.2;margin:34px 0 8px}}h3{{font-size:17px;margin:18px 0 4px}}p{{margin:0 0 9px}}ul,ol{{margin:0 0 9px;padding-left:20px}}li{{margin:0 0 4px}}i{{font-style:normal;color:{ms.SOFT}}}.by{{color:{ms.SOFT}}}.lead{{font-size:19px;margin:16px 0}}.red{{color:#c0392b}}
blockquote{{margin:20px 0 6px;color:{ms.SOFT};font-size:15px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0 12px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;vertical-align:top;padding:5px 12px 5px 0;border-bottom:1px solid {ms.LINE}}}th{{color:{ms.SOFT};font-weight:500}}.wide{{overflow-x:auto}}img{{width:100%;height:auto;display:block}}.two{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin:8px 0}}.bar{{display:flex;height:22px;gap:2px;margin:6px 0 4px}}.ok{{background:{ms.BLUE}}}.bad{{background:#c0392b}}.sent{{background:#d5d4cf}}.steps td:first-child{{white-space:nowrap;font-weight:600}}
@media(max-width:640px){{.two{{grid-template-columns:minmax(0,1fr)}}}}@media print{{body{{max-width:none;padding:0;font-size:9.7pt;line-height:1.38}}h1{{font-size:21pt}}h2{{font-size:14.5pt;margin-top:17pt}}h3{{font-size:11pt;margin-top:10pt}}.lead{{font-size:12pt;margin:9pt 0}}table{{font-size:8.8pt}}th,td{{padding:2.4px 9px 2.4px 0}}blockquote{{font-size:9.3pt;margin:8pt 0 3pt}}p{{margin-bottom:5pt}}.two{{margin:2pt 0}}.two h3{{margin-top:3pt}}h2,h3,blockquote,thead{{break-after:avoid}}tr,img,.two,.flow{{break-inside:avoid}}.new{{break-before:page;margin-top:0}}}}</style></head><body>
<h1>What we did and what we found</h1><p class=by>ECG Guardian. Dan Ben-Ezra, Lauren Albandak, Melea Ohayon. Status on 30 December 2026.</p>
<p class=lead><b>Our system reads {p(t2.alone, 0)} of ECGs alone, with a mistake in {p(t2.wrong)} of them</b> (95% CI {rng(t2.wrong_lo, t2.wrong_hi)}). It sends all others to the cardiologist. The language-model agent did not make these decisions better, but it is good at finding technical errors in ECG reports.</p>
<h3>What happens to the {n:,} ECGs of fold 9</h3><p>Strict limit (2% mistakes allowed)</p>{flow(int(t2.n_alone), int(t2.n_wrong))}<p>Looser limit (5% allowed)</p>{flow(int(t5.n_alone), int(t5.n_wrong))}
<p>If the models had to answer every ECG alone, {all_wrong} of {n:,} ({p(all_wrong / n, 0)}) would have at least one mistake among the 17 answers.</p>

<h2>What we did, step by step</h2>{table(["Step", "What", "Result"], [
("1. Data", "PTB-XL: 21,799 ECGs of 18,869 patients, 17 findings. We looked at how common the findings are, age, sex, noise and uncertain labels.", "Findings are rare (1.8% to 11%), so we use AUROC. No patient is in two folds."),
("2. Four models", "Jev (no ECG training), XGBoost, a CNN trained from scratch, and ECGFounder with a new last layer.", "ECGFounder, XGBoost and the CNN are close. Jev is weaker but needs no training."),
("3. Combination", "ECGFounder and XGBoost joined into one probability per finding.", "Clearest gain on the unclear answers: mean AUROC 0.788, against 0.737 and 0.643 alone."),
("4. Agent", "Hermes, a language-model agent with tools to measure the ECG again. We tried eight jobs and designs.", "One worked: finding technical errors in reports."),
("5. Sure or not sure", "A limit on the probability decides who answers.", f"{p(t2.alone, 0)} of ECGs alone, {p(t2.wrong)} of them with a mistake.")], "steps")}
<h3>The four models (AUROC on fold 9)</h3>{table(["Model", "Rhythm", "Conduction", "Structure", "All 17"], [("Jev", "0.927", "0.868", "0.861", "0.886"), ("XGBoost", "0.979", "0.974", "<b>0.946</b>", "0.966"), ("CNN from scratch", "0.968", "0.981", "0.943", "0.963"), ("ECGFounder + new layer", "<b>0.987</b>", "<b>0.985</b>", "0.937", "<b>0.969</b>")])}
<p>These are the numbers from our progress report of 23 December. In a second run with 95% CIs, Jev had {ci('jev')} (0.873–0.894), XGBoost {ci('xgb')} (0.961–0.969) and ECGFounder {ci('ef')} (0.964–0.971). <b>The intervals of the last two overlap, so “about equal” is safer than “ECGFounder is best”.</b> The CNN has not been repeated with CIs.</p>

<h2 class=new>Answers to Hillel’s four points</h2>
<blockquote>1. Define “sure” with a number. Check calibration first.</blockquote>
<p><b>Done.</b> For each ECG we compute the chance that at least one of the 17 answers is wrong. If it is under the limit, the system answers. The limit is chosen on fold 8 and only checked on fold 9.</p>
<p><b>The chance means what it says:</b> on average the system expected a mistake in {p(ms.stated)} of ECGs, and {p(ms.true)} had one. The limits held up fairly well: 2% allowed gave {p(t2.wrong)}, 5% allowed gave {p(t5.wrong)} ({rng(t5.wrong_lo, t5.wrong_hi)}), so the second was slightly loose.</p>
<blockquote>2. Plot the error rate against coverage.</blockquote><p><b>Done.</b> The left chart shows this trade-off. The right chart is the calibration from point 1.</p>
<div class=two><div><h3>More ECGs alone, more mistakes</h3><img alt="Error rate against coverage" src="{ms.curve}"></div><div><h3>Stated chance and what really happened</h3><img alt="Calibration by tenths of ECGs" src="{ms.cal}"></div></div>
<p>The suggested sentence, “no more errors than the cardiologist-only baseline”, cannot be shown with our data. The labels play the cardiologist, so that baseline has zero errors by definition. What we can report: <b>the system takes {p(t2.alone, 0)} of the ECGs off the cardiologist’s hands, and {t2.n_wrong:.0f} of all {n:,} ECGs ({p(t2.n_wrong / n)}) end with a mistake.</b></p>
<blockquote>3. Simulate the cardiologist with the true labels. Learning from feedback is a future step or a small simulation.</blockquote>
<p><b>Done.</b> Every ECG that is sent gets its true label. We also ran the small simulation: Hermes heard the right answer after each patient and rewrote its own rules. It got 7 and 8 of 8 on patients it had learned from, but 4, 6 and 4 of 8 on new ones. So it memorized more than it learned.</p>
<p><b>Future step:</b> update the limit itself from the cardiologist’s answers. The cardiologist would also have to check a random share of the “sure” ECGs. Otherwise the system never hears about the mistakes it let through.</p>
<blockquote>4. Split by patient, 95% CIs, and results per condition.</blockquote>
<p><b>Done.</b> No patient is in two folds, and all CIs come from 1,000 resamples of patients. Atrial fibrillation does hide weaker findings:</p>
<ul><li><b>Hardest to recognise:</b> ST depression (AUROC {D.auroc['std']:.3f}), anterior infarction ({D.auroc['ami']:.3f}) and ischemia ({D.auroc['isch']:.3f}), against {D.auroc['af']:.3f} for atrial fibrillation.</li><li><b>Most often missed when the system answers alone (5% limit):</b> sinus bradycardia ({D.missed['brady']} of {D.have_it['brady']}), first degree AV block ({D.missed['avb1']} of {D.have_it['avb1']}) and ST depression ({D.missed['std']} of {D.have_it['std']}).</li><li><b>Age matters too:</b></li></ul>
<table><tr><th>Age<th>Answered alone<th>With a mistake (95% CI)</tr>{ms.ages}</table>
<blockquote>Langfuse is fine for tracking, but put your time into the question, the methods and the results first.</blockquote><p>We have not connected Langfuse. Every answer of the agent is saved in files with its reason.</p>

<h2 class=new>All 17 findings</h2><p>5% limit, fold 9. “Missed” means the patient has the finding, was answered alone, and was told no.</p><div class=wide><table><tr><th>Finding<th>ECGs with it<th>AUROC (95% CI)<th>Missed (95% CI)</tr>{ms.rows}</table></div>
<h2>What we tried with the agent</h2><p>In the tests of “sure but wrong”, half of the models’ answers were wrong on purpose. Guessing therefore gives about half right.</p>{table(["Job", "Test", "Result"], HERMES)}
<p><b>Why it fails there:</b> three mistakes were missed by both language models, and each time they were very sure. Those ECGs do not show the usual signs in the pictures and numbers we give the agent. Either the sign is too subtle, or the label is wrong. We cannot tell which. These tests are small, so a small benefit is still possible.</p>

<h2 class=new>Are we ready to submit?</h2><p>Lecture 7 (23 December) says: <b>final submission on 6 January</b>, with these four things in our repo.</p>
{table(["Needed", "Now", "Still to do"], [
("Specs in .kiro/specs/", "Rewritten on 30 December for the system in this report: 47 checkable requirements, design, 18 tasks, and the steering files. The first 8 tasks are done.", "All three of us read and approve them. Then tasks 9 to 18."),
("Data preparation, model and evaluation code", "It works, and the tests pass. The newest part exists on one computer only.", "Commit in small steps and push. Merge the branches."),
("A short report with results", "This document has the content.", "Move it into the LaTeX template from the course site."),
("Everything pushed to the repo", "No. About 105 new or changed files are not pushed.", "Push, without data and keys.")])}
<h3>Known problems</h3><ul><li><b>Heart axis:</b> our measurement is far off in about 11% of ECGs, and XGBoost learned from it. Fix it and retrain before the final test.</li><li><b>Uncertain labels:</b> 8 uncertain conduction labels count as “absent”. Leaving them out hardly changes the result, but we will correct it when we retrain.</li><li><b>Fold 9 was used many times</b> during development, so its numbers may be slightly too good. Fold 10 has not been used and is there for one final test.</li><li><b>Folds:</b> the README says that we train on folds 1–8. XGBoost and ECGFounder in this system, and the CNN, learn on folds 1–7. The report must say 1–7.</li><li><b>Labels:</b> we treat them as always right. Real cardiologists disagree sometimes.</li></ul>
<h3>Proposed plan</h3>{table(["Date", "What"], [("30 December", "Meeting with Hillel. Agree on the limit and the main question."), ("31 December", "Commit and push everything. Fix the heart axis."), ("1–2 January", "Retrain XGBoost, repeat fold 9."), ("3 January", "Final test on fold 10, once, with everything fixed in advance."), ("4–5 January", "Report in the LaTeX template. Each of us reads the code and the report."), ("6 January", "Submit.")], "steps")}
<h3>Questions for Hillel</h3><ol><li>Is 6 January still the final submission date?</li><li>Is a fixed limit (2% or 5% of ECGs with a mistake) a good replacement for the “cardiologist-only” comparison?</li><li>Is a well-documented negative result for the agent fine as a second part of the report?</li></ol>
<h3>Use of AI</h3><p>Claude Code helped to write the code and this document. Gemini and GPT models were used inside the experiments, as described above.</p></body></html>"""
(RESULTS_DIR / "summary" / "report.html").write_text(page, encoding="utf-8"); print("report.html", len(page) // 1024, "KB; without a limit", all_wrong, "of", n)
