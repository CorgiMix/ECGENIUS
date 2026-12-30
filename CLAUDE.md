# ECG Guardian: Hermes ECG agent (branch Lauren_a)

This file tells Claude Code what was decided before this session. Read it first, then the plan in
`.kiro/specs/ecg-guardian/` (requirements.md, design.md, tasks.md). The plan changed on 30 December 2026: where this
file and the spec disagree, follow the spec.

## How to talk to Lauren
- She is new to coding. Use short, simple English. One small step at a time.
- Give the exact command, say what she should see, then wait for her result.
- She works on Windows, PowerShell, in Kiro. Explain what a change does before making it.

## The project
Team: Dan Ben-Ezra, Lauren Albandak, Melea Ohayon. Course: Data Science in Healthcare.
Final test and report: 30 December 2026. Presentation: January 2027.

1. Done by the team: compare 4 models on 17 ECG findings (PTB-XL fold 9). Mean AUROC: Jev 0.886,
   XGBoost 0.966, CNN 0.963, ECGFounder 0.969. The three trained models are about equal.
2. Lauren's part: an agent built on Hermes Agent (Nous Research). Hermes acts like the doctor. It uses two
   tools, answers yes / no / not_sure, and sends "not_sure" to the cardiologist (simulated with the PTB-XL
   label). It improves by rewriting its own instructions (SKILL.md), not by retraining a model.

Findings: all 17 (Lauren's decision, 25 December 2026; before that, 3): `af`, `pvc`, `pac`, `brady`, `tachy`, `sinus_arrhythmia`, `clbbb`, `crbbb`, `irbbb`, `avb1`, `lafb`, `imi`, `asmi`, `ami`, `lvh`, `isch`, `std`.
They are defined once, in `ecg_guardian/agent_findings.py`.

## The two tools
- `ecgfounder`: ECGFounder's probabilities.
- `decide`: Gemini Decision (Google), one setting `DECISION_MODEL`, default `gemini-decision-2`.
  It replaced Jev in the agent. Keep the old Jev code: the 4-model comparison needs it.
Both only read a JSON cache. `scripts/precompute.py` makes that cache first and is the only script that calls Google.

## The learning loop (the heart of the project)
For each finding:
1. Give Hermes an ECG from fold 8. It does not see the cardiologists' answer.
2. Hermes uses its two tools, ECGFounder and Gemini Decision, and answers yes / no / not_sure with a
   probability. "not_sure" goes to the cardiologist.
3. After a batch of 20 ECGs, show Hermes the correct PTB-XL answers for that batch.
4. Hermes looks at its mistakes, works out why they happened, and proposes ONE change to its SKILL.md.
5. Test the change on the fixed fold 9 sample. Clearly better: keep it. Otherwise: throw it away.
6. Repeat, at most 3 proposals per finding.
7. Lock the instructions and test once on fold 10.

Why a batch and not after every ECG: one unusual ECG could teach a wrong rule.
Why the fold 9 test: a change can also make things worse.

## Two separate Python environments
| | Where | Runs |
|---|---|---|
| Project | `C:\KIRO-project\ECGENIUS-1\.venv` (use `uv run python ...`) | precompute, labels, scoring, learning loop |
| Hermes | `C:\KIRO-project\hermes-agent` | the plugin and anything that imports `AIAgent` |

`HERMES_HOME` is `C:\KIRO-project\hermes-home`. Never edit files inside `hermes-agent`.
Hermes model: `upstage/solar-mini-4-5:free`, provider `nous`. Tool search must stay off
(`hermes config set tools.tool_search.enabled off`), or Hermes hides our tools.
`scripts/smoke_hermes.py` shows how to start Hermes with the saved provider and only our two tools.

## Rules that must not be broken
- Hermes never sees labels, except the fold 8 learning batch after it has answered.
- ECGFounder's head must be trained on folds 1-7. Hermes learns on fold 8. Fold 9 checks each change.
- Fold 10 is used once, at the very end, with `--final`. Never open it before.
- Placeholder ECGFounder values (0.5) are for dry runs only. Never report results from them.
- Keep a SKILL.md change only if AUROC on the fixed fold 9 sample rises by more than 0.02 and the paired
  bootstrap 95% CI of the difference is above 0. At most 3 proposals per finding.
- Compare: `ecgfounder_only`, `decision_only`, `hermes_before`, `hermes_after`. "No improvement" is a valid result.
- Never print, commit or ask for the keys in `.env`. Work on `Lauren_a`, never on `main`.
- Stay on free plans. Ask before anything that costs money.

## Status on 24 December 2026
- Done: Hermes installed, plugin works, smoke test PASS (one made-up ECG, 6 seconds).
- Written, not yet run with a real key: `ecg_guardian/decision.py`, `scripts/precompute.py`.
  Test: `uv run python scripts\precompute.py --check`
- Waiting for Melea: `data/ecgfounder_probs.csv` (columns ecg_id and the 17 finding names; folds 8 and 9), and which
  folds the head was trained on.

## Next steps
1. Run the `--check` above, then `--fold 8 --dry-run`.
2. Write the 17 `.hermes/skills/<finding>/SKILL.md` files, each with a `SKILL.md.orig` copy.
3. `scripts/run_hermes.py`: many ECGs, one new session each, JSONL output, no labels.
4. `scripts/learning_loop.py`, then `scripts/compare.py`.
5. When Melea's file arrives: real runs on folds 8 and 9. On 30 December: fold 10, once.
Commit after each step that works.
