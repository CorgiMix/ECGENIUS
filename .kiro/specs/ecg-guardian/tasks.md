# Implementation Plan

## Overview

One task, one review, one commit. This plan was rewritten on 30 December 2026, after the project changed. Tasks 1 to 8 were already built then, so they describe finished work. Tasks 9 to 18 are planned.

## Tasks

### Done

- [x] 1. Data, labels and folds
  - `ecg_guardian/labels.py`, the three panels, `scripts/run_eda.py`, `tests/test_labels.py`
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.6, 2.4_
- [x] 2. Measurements and R peaks
  - `ecg_guardian/features.py`, `ecg_guardian/morphology.py`, `tests/test_features_rhythm.py`
  - _Requirements: 4.1, 4.2_
- [x] 3. Jev, XGBoost and the CNN on fold 9
  - `scripts/run_panel.py`, `scripts/run_boosting.py`, `scripts/run_cnn.py`
  - _Requirements: 2.1, 2.3, 3.1, 3.3_
- [x] 4. ECGFounder with our own last layer, and XGBoost on folds 1 to 7
  - `ecg_guardian/ecgfounder.py`, `scripts/run_ecgfounder.py`, `scripts/run_xgboost_agent.py`
  - _Requirements: 2.1, 3.1, 3.4_
- [x] 5. Combination of the two models
  - `ecg_guardian/combine.py`, `tests/test_combine.py`
  - _Requirements: 2.2, 5.1, 5.2_
- [x] 6. Risk, limits and evaluation on fold 9
  - `ecg_guardian/autonomy.py`, `scripts/run_autonomy.py`, `tests/test_autonomy.py`
  - _Requirements: 5.3, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 8.8_
- [x] 7. Hermes looks for technical errors in reports
  - `ecg_guardian/review.py`, `scripts/run_review.py`, `tests/test_review.py`
  - _Requirements: 8.1, 8.2, 8.5, 8.6, 8.7_
- [x] 8. Hermes looks for answers that are sure but wrong: with pictures, lessons, a checklist and its own skill
  - `scripts/run_second_look.py`, `scripts/run_with_examples.py`, `scripts/run_learning_loop.py`, `scripts/run_better_prompt.py`, `scripts/run_skill_rounds.py`, and their tests
  - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.7_

### To do before the final test

- [ ] 9. Repair the heart axis
  - Write a failing test first: a made-up ECG with a known axis. Then fix `median_beat` or the axis in `ecg_guardian/morphology.py`
  - Count the ECGs in folds 1 to 9 that are more than 60 degrees off
  - _Requirements: 4.3_
- [ ] 10. Treat uncertain conduction labels as uncertain
  - Change `labels()` in `ecg_guardian/conduction_panel.py`, add a test to `tests/test_agent_findings.py`
  - _Requirements: 1.5_
- [ ] 11. Retrain on the repaired data and repeat fold 9
  - Raise `VERSION` in `scripts/run_xgboost_agent.py`, then run it, `run_ecgfounder.py` and `run_autonomy.py`
  - Keep the old results and write down what changed
  - _Requirements: 2.1, 2.3, 5.1, 7.1_
- [ ] 12. One table for the four models, with CIs by patient
  - Needs the CNN probabilities (`results/cnn_fold9/per_record.csv`) from Melea
  - Use the XGBoost model that learned on folds 1 to 7, so that the comparison is fair
  - _Requirements: 3.1, 3.2, 7.3_
- [ ] 13. Add `--final` to `scripts/run_autonomy.py`
  - Fold 10 with the weights and limits from fold 8, saved to `results/final/`, refused if that folder has results
  - Test it with fold 9 in the place of fold 10
  - _Requirements: 2.4, 9.2, 9.3, 9.4_
- [ ] 14. Choose the main limit: 2% or 5%
  - Discuss it with Hillel. Write the choice here before fold 10 is opened: ______
  - _Requirements: 9.1_
- [ ] 15. Commit in small steps, merge the branches and push
  - Check that no data, weights, results or keys are included, and that the tests pass on a second computer
  - _Requirements: 9.1, 10.1, 10.2_

### Final test and report

- [ ] 16. Run the final test on fold 10, once
  - _Requirements: 9.1, 9.2, 9.3, 9.4_
- [ ] 17. Write the report in the LaTeX template of the course
  - Every number comes from a script. Include the negative results of Hermes and the use of AI
  - _Requirements: 7.1, 7.2, 7.4, 7.6, 10.3_
- [ ] 18. Every team member reads the code and explains one part to the others
  - _Requirements: 10.3_

## Order

```
9 ──┐
10 ─┴─> 11 ──> 12 ─┐
13 ────────────────┼──> 15 ──> 16 ──> 17 ──> 18
14 ────────────────┘
```
