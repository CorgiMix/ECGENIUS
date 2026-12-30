# Requirements Document

## Introduction

ECG Guardian reads a 12-lead ECG, answers yes or no for 17 findings, and decides whether it is sure enough to answer alone. If it is not sure, the ECG goes to the cardiologist.

**Main question:** how many ECGs can the system answer alone, and how many of those have a mistake?

**Second question:** can a language-model agent (Hermes) make the system safer?

This spec replaces the plan of 25 December 2026, in which Hermes itself decided when it was not sure. The older plan is in the history of the branch `Lauren_a`.

## Glossary

- **Finding**: one of the 17 conditions in `ecg_guardian/agent_findings.py`: `af`, `pvc`, `pac`, `brady`, `tachy`, `sinus_arrhythmia` (rhythm); `clbbb`, `crbbb`, `irbbb`, `avb1`, `lafb` (conduction); `imi`, `asmi`, `ami`, `lvh`, `isch`, `std` (structure).
- **Fold**: one of the 10 parts of PTB-XL (`strat_fold`).
- **Uncertain label**: a diagnosis that the cardiologist gave with a likelihood under 50. It is neither yes nor no.
- **Risk**: the stated chance that at least one of the 17 answers for an ECG is wrong.
- **Limit**: the highest risk at which the system still answers alone.
- **Allowed share**: the share of ECGs answered alone that may have a mistake (2%, 5% or 10%). It is used to choose the limit.
- **Mistake**: an ECG answered alone with at least one wrong answer among the 17.
- **Coverage**: the share of all ECGs that the system answers alone.
- **Cardiologist (simulated)**: the PTB-XL label. It is always taken as correct.
- **CI**: 95% confidence interval.

## Requirements

### Requirement 1: Data and labels

**User Story:** As a researcher, I want clean labels and a split by patient, so that the results are not too good by accident.

#### Acceptance Criteria

1. WHEN the PTB-XL table is loaded, THE SYSTEM SHALL hold 21,799 ECGs of 18,869 patients.
2. WHEN the data is split, THE SYSTEM SHALL keep all ECGs of a patient in the same fold.
3. WHEN a rhythm finding or ST depression is written in the PTB-XL codes of an ECG, THE SYSTEM SHALL label it as present, whatever its likelihood is.
4. WHEN any other finding has a likelihood of 50 or more, THE SYSTEM SHALL label it as present.
5. IF any other finding has a likelihood under 50, THEN THE SYSTEM SHALL label it as uncertain, and leave it out of training and scoring for that finding only.
6. WHEN the data analysis runs, THE SYSTEM SHALL save the number of ECGs per finding, the age and sex of the patients, and the noise notes to `results/eda/`, and show only the size of fold 10.

### Requirement 2: Use of the folds

**User Story:** As a researcher, I want every fold to have one job, so that nothing is tested on data it has learned from.

#### Acceptance Criteria

1. WHEN XGBoost, the CNN or the last layer of ECGFounder learns, THE SYSTEM SHALL use folds 1 to 7 only.
2. WHEN the training of the CNN is stopped, the two models are combined, or a limit is chosen, THE SYSTEM SHALL use fold 8.
3. WHEN a result is reported during development, THE SYSTEM SHALL calculate it on fold 9.
4. IF fold 10 is requested without `--final`, THEN THE SYSTEM SHALL not read its signals or calculate any result on it.

### Requirement 3: Comparison of four models

**User Story:** As a researcher, I want to compare four models on the same ECGs, so that I know which ones to build on.

#### Acceptance Criteria

1. WHEN the models are compared, THE SYSTEM SHALL score Jev, XGBoost, the CNN and ECGFounder on the same ECGs and the same labels.
2. WHEN a model is scored, THE SYSTEM SHALL report the AUROC of each finding, the mean per type (rhythm, conduction, structure) and the mean of all 17, each with a CI.
3. WHEN Jev answers, THE SYSTEM SHALL give it only measurements written as words, never a label.
4. WHEN ECGFounder is loaded, THE SYSTEM SHALL check that the weights file is the published one, and stop if it is not.

### Requirement 4: Measurements

**User Story:** As a cardiologist, I want correct measurements, because XGBoost and the agent rely on them.

#### Acceptance Criteria

1. WHEN the R peaks are found, THE SYSTEM SHALL give their positions at 500 Hz, so that the heart rate of a test signal is correct.
2. IF a measurement cannot be made, THEN THE SYSTEM SHALL store it as missing and continue with the next one.
3. WHEN the heart axis is measured on folds 1 to 9, THE SYSTEM SHALL differ by more than 60 degrees from the axis calculated from the R and S wave heights in I and aVF in fewer than 2% of the ECGs.

### Requirement 5: One probability per finding

**User Story:** As a cardiologist, I want one honest probability per finding, so that I do not have to compare two models myself.

#### Acceptance Criteria

1. WHEN ECGFounder and XGBoost have both answered, THE SYSTEM SHALL combine them into one probability per finding, with weights learned on fold 8.
2. WHEN probabilities for fold 8 are needed to choose a limit, THE SYSTEM SHALL calculate them with weights learned from other patients.
3. WHEN the combination is checked, THE SYSTEM SHALL save the stated and the true share of positives, and of ECGs with a mistake, to `results/autonomy/calibration.csv`.

### Requirement 6: Sure or not sure

**User Story:** As a cardiologist, I want to receive only the ECGs that the system is not sure about, so that I save time without losing safety.

#### Acceptance Criteria

1. WHEN the 17 probabilities of an ECG are known, THE SYSTEM SHALL calculate its risk as 1 − Π(1 − min(p, 1 − p)).
2. WHEN a limit is chosen, THE SYSTEM SHALL take the highest risk on fold 8 at which the share of mistakes among the ECGs answered alone is not above the allowed share.
3. IF no risk on fold 8 meets the allowed share, THEN THE SYSTEM SHALL send every ECG to the cardiologist.
4. WHEN the risk of an ECG is at or under the limit, THE SYSTEM SHALL answer all 17 findings alone.
5. IF the risk of an ECG is above the limit, THEN THE SYSTEM SHALL send the whole ECG to the cardiologist and use the PTB-XL label as the answer.
6. WHEN the answers of an ECG are checked, THE SYSTEM SHALL not count an uncertain label as a mistake.

### Requirement 7: Evaluation

**User Story:** As a reader of the report, I want to see the price of every extra ECG that is answered alone, and for whom the system is weaker.

#### Acceptance Criteria

1. WHEN the system is evaluated, THE SYSTEM SHALL report the coverage and the share of mistakes at the 2%, 5% and 10% limits, for both models together and for each model alone.
2. WHEN the system is evaluated, THE SYSTEM SHALL save a plot of the share of mistakes against the coverage to `results/autonomy/curve.png`.
3. WHEN a result is reported, THE SYSTEM SHALL give a CI from 1,000 resamples of whole patients.
4. WHEN the findings are evaluated, THE SYSTEM SHALL report for each of the 17 the AUROC, the patients who were answered alone and told "no" although they have it, and the false alarms.
5. IF nobody with a finding was missed, THEN THE SYSTEM SHALL report the exact upper bound of the CI, not 0% to 0%.
6. WHEN the system is evaluated, THE SYSTEM SHALL report the coverage and the share of mistakes by sex, by age group and by noise note.

### Requirement 8: Experiments with the Hermes agent

**User Story:** As a researcher, I want to test the agent fairly, so that I can say what it adds, even if the answer is "nothing".

#### Acceptance Criteria

1. WHEN Hermes starts on a new patient, THE SYSTEM SHALL open a new session without memory of earlier patients.
2. WHEN Hermes judges a patient, THE SYSTEM SHALL not show it the label of that patient or tell it that an error was planted.
3. WHEN Hermes learns from mistakes, THE SYSTEM SHALL test what it learned on patients it has not learned from.
4. WHEN Hermes is tested on answers that the models are sure about, THE SYSTEM SHALL use equal numbers of right and wrong answers, so that guessing gives 50%.
5. WHEN Hermes looks for technical errors in a report, THE SYSTEM SHALL compare it on the same reports with a single answer without the correction loop and with a simple program.
6. IF the note of Hermes contains a number that is not in the report and was not measured, THEN THE SYSTEM SHALL send the note back to Hermes for correction.
7. IF a paid run would go over its cost limit, THEN THE SYSTEM SHALL stop starting new patients and save the finished ones.
8. WHEN the coverage and mistakes of Requirements 6 and 7 are calculated, THE SYSTEM SHALL not use any answer of Hermes.

### Requirement 9: Final test

**User Story:** As a reader of the report, I want one test on patients that nobody has looked at, so that I can trust the numbers.

#### Acceptance Criteria

1. WHEN the final test is prepared, THE SYSTEM SHALL have the code, the weights, the limits and the main limit committed before fold 10 is opened.
2. WHEN `--final` is given, THE SYSTEM SHALL evaluate fold 10 as in Requirement 7, with the weights and limits from fold 8.
3. WHEN the final test is finished, THE SYSTEM SHALL save its results to `results/final/`, apart from those of fold 9.
4. IF results in `results/final/` already exist, THEN THE SYSTEM SHALL refuse to run the final test again.

### Requirement 10: Repository

**User Story:** As a team member, I want to run the project from the repository, so that all of us can check and explain it.

#### Acceptance Criteria

1. WHEN files are committed, THE SYSTEM SHALL leave out ECG data, model weights, results, and keys.
2. WHEN `pytest` runs on a computer without PTB-XL, THE SYSTEM SHALL skip the tests that need the data and run all others.
3. WHEN a table or figure is used in the report, THE SYSTEM SHALL have a script in `scripts/` that makes it.
