# Design Document

## Overview

Two models read each ECG. Their answers are combined into one probability per finding. From the 17 probabilities we calculate one number, the risk of any mistake. One limit on that number decides who answers: the system or the cardiologist. Hermes is tested beside this pipeline and does not change its answers.

## Architecture

```
PTB-XL ──> labels and folds ──┬──> measurements ──> XGBoost ───────┐
                              │                                    ├──> combination ──> risk ──> limit ──┬──> answer alone
                              └──> raw signal ──> ECGFounder ──────┘    (fold 8)                (fold 8) └──> cardiologist

Compared, but not in the pipeline:  Jev, CNN from scratch
Tested beside the pipeline:         Hermes agent
```

| Fold | Job |
|---|---|
| 1–7 | XGBoost, the CNN and the last layer of ECGFounder learn. ECGFounder's weight decay is chosen by learning on 1–6 and scoring 7. |
| 8 | The CNN stops, the combination learns, the limits are chosen, Hermes learns. |
| 9 | All results during development. |
| 10 | One final test. Locked behind `--final`. |

## Components

| Step | Module | Script | Output |
|---|---|---|---|
| Labels, folds | `labels.py`, `agent_findings.py`, `rhythm_panel.py`, `conduction_panel.py`, `structure_panel.py` | `run_eda.py` | `results/eda/` |
| Measurements | `signals.py`, `features.py`, `segment.py`, `morphology.py` | used by the scripts below | cache outside the repo |
| Jev | `jev.py` | `run_panel.py` | `results/tier<1-3>_fold9/` |
| CNN | `preprocess.py` | `run_cnn.py` | `results/cnn_fold9/` |
| ECGFounder | `ecgfounder.py` | `run_ecgfounder.py` | `data/ecgfounder_probs.csv` |
| XGBoost | – | `run_xgboost_agent.py` | `data/xgboost_probs.csv` |
| Combination | `combine.py` | `run_autonomy.py` | – |
| Sure or not sure | `autonomy.py` | `run_autonomy.py` | `results/autonomy/` |
| Agent: errors in reports | `hermes.py`, `review.py` | `run_review.py` | `results/review/` |
| Agent: sure but wrong | `examples.py`, `learning.py`, `skill_rounds.py` | `run_second_look.py`, `run_with_examples.py`, `run_learning_loop.py`, `run_better_prompt.py`, `run_skill_rounds.py` | one folder each in `results/` |
| Report | – | `make_summary.py`, `make_report.py` | `results/summary/` |

Modules are in `ecg_guardian/`, scripts in `scripts/`.

## Models

| Model | Input | Settings |
|---|---|---|
| Jev | Measurements as words | No training on ECGs |
| XGBoost | Measurements as numbers | One model per finding: 300 trees, depth 4, learning rate 0.05, fixed in advance |
| CNN | 12 leads, 10 s, 100 Hz | 1D ResNet with 5 blocks and 17 outputs, stopped on fold 8 |
| ECGFounder | 12 leads, 10 s, 500 Hz | Published network, frozen: 1,024 features. We train one linear layer for the 17 findings. |

**Combination.** Logistic regression on the log-odds of ECGFounder and XGBoost. Each model has a general weight plus a small correction per finding, so rare findings borrow from the others. No single model may be more certain than 0.5% or 99.5%.

## Key Decisions

1. **One risk per ECG, not one per finding.** A cardiologist who gets an ECG reads all of it. So one doubtful finding is enough to send the whole ECG.
2. **The risk treats the 17 answers as independent.** They are not. We therefore use the risk to rank the ECGs, choose the limit from real mistakes on fold 8, and check on fold 9 that the stated chance comes true.
3. **The limit is chosen on patients the combination did not learn from** (5 parts, split by patient). Otherwise the limit would be too loose.
4. **AUROC for the models, mistakes and coverage for the system.** Findings are rare (1.8% to 11%), so accuracy would look good for a model that always says "no".
5. **CIs resample patients, not ECGs**, because ECGs of the same patient are alike.
6. **No comparison with "cardiologist only".** The labels play the cardiologist, so that baseline has no mistakes by definition. We report the share of mistakes at a fixed limit instead.
7. **Hermes stays outside the pipeline.** It did not recognise the models' confident mistakes reliably on new patients. The report describes this as a negative result.

## Data Files

| File | Columns |
|---|---|
| `data/ecgfounder_probs.csv`, `data/xgboost_probs.csv` | `ecg_id` and one probability per finding, folds 8 and 9 (10 only with `--final`) |
| `results/autonomy/limits.csv` | system, allowed share, limit, coverage and mistakes with CIs |
| `results/autonomy/diseases.csv` | per finding: AUROC, ECGs with it, sent, missed, false alarms, CIs |
| `results/autonomy/groups.csv` | coverage and mistakes by sex, age and noise note |
| `results/autonomy/calibration.csv` | stated and true share per group of probabilities |

## Error Handling

- Wrong or incomplete ECGFounder weights: stop. Never run with random values.
- A measurement fails: store it as missing. XGBoost can handle missing values.
- Hermes gives an unreadable answer: ask once more, then record it as failed.
- The cost limit of a paid run is reached: finish and save, start nothing new.

## Testing Strategy

`pytest` runs without keys and without the internet. Tests that need PTB-XL are skipped where it is missing.

| Requirement | How it is checked |
|---|---|
| 1.1–1.3, 1.5 | `test_labels.py`, `test_agent_findings.py` (1.5 so far only for the structure findings) |
| 2.4 | `test_api_http.py` for the API; the scripts stop or leave fold 10 out |
| 3.4 | Checksum in `ecgfounder.py` |
| 4.1, 4.2 | `test_features_rhythm.py`, `test_api_extract.py` |
| 5.1 | `test_combine.py` |
| 6.1–6.3, 6.6 | `test_autonomy.py` |
| 7.3 | `test_autonomy.py` (whole patients are drawn) |
| 8.2, 8.3, 8.5, 8.6 | `test_review.py`, `test_learning.py`, `test_loops.py` |
| 1.4, 1.6, 2.1–2.3, 3.1–3.3, 5.2, 5.3, 6.4, 6.5, 7.1, 7.2, 7.4–7.6, 8.1, 8.4, 8.7, 8.8 | No own test yet: read the script and its output |
| 4.3, 9.1–9.4, 10.1–10.3 | Open, see tasks 9 to 18 |

## Known Limits

- The heart axis is more than 60 degrees off in about 11% of the ECGs, and XGBoost learned from it (task 9).
- 8 conduction labels in folds 1 to 9 are uncertain but count as "absent" (task 10).
- Fold 9 was used many times during development, so its results may be slightly too good.
- The labels are taken as correct, but cardiologists sometimes disagree.
- One dataset only. We do not know how the system works in another hospital.
