# Requirements Document

## Introduction

The ECG Hermes Agent adds an agentic decision layer on top of the existing ECG Guardian pipeline. Hermes is the real Hermes Agent repository cloned at `C:\KIRO-project\hermes-agent`. It receives exactly two tools — a placeholder for ECGFounder (a pre-trained foundation model) and a Gemini Decision-backed decide tool — registered as a Hermes plugin in `scripts/ecg_tools_plugin/` without editing any file inside the Hermes Agent repository. For each ECG and finding, Hermes answers `yes`, `no`, or `not_sure` and returns a probability in [0, 1]. Each ECG/finding evaluation uses a new Hermes session with memory disabled. Uncertain answers are escalated to the cardiologist, simulated by the PTB-XL ground-truth label.

The project uses Python 3.15 in the project `.venv`; Hermes uses Python 3.14 in its own virtual environment. These two environments cannot share imports. A precompute script (`scripts/precompute.py`) runs in the project `.venv` to load PTB-XL data, compute measurements via `ecg_guardian`, and obtain probabilities from ECGFounder and Gemini Decision, writing a label-free JSON cache. The Hermes evaluation script (`scripts/run_hermes.py`) and the `ecg_tools_plugin/` plugin both run in the Hermes environment and read exclusively from that cache; they never import `ecg_guardian`, `pandas`, or any project-specific module. Label access, AUROC computation, and scoring always run in the project `.venv`.

The agent addresses three findings: 1st-degree AV block (AVB1), incomplete right bundle branch block (IRBBB), and ST depression (STD). SKILL.md files are stored at `.hermes/skills/<finding>/SKILL.md`, one subdirectory per finding. The system prompt injection of SKILL.md content happens via Hermes plugin configuration.

A learning loop lets Hermes propose up to 3 SKILL.md updates per finding after reviewing a balanced, randomised batch from fold 8 (10 ECGs with the finding present, 10 absent). A proposal is kept only when fold 9 AUROC improves by more than 0.02 and the paired bootstrap 95% CI of the difference has its lower bound above 0. Fold 9 is used exclusively for SKILL.md validation; fold 10 is the sealed final evaluation fold, used only with `--final`. When ECGFounder is a placeholder, the learning loop and comparison script require `--dry-run` to proceed, and all output goes to `results/dry_run/`. All ECGFounder calls use a clearly marked placeholder until the real model is available.

## Glossary

- **Hermes**: The real Hermes Agent from the repository at `C:\KIRO-project\hermes-agent`. Hermes receives its tools through a plugin registered in `scripts/ecg_tools_plugin/`; the Hermes Agent repository files are never modified. Each ECG/finding evaluation creates a new Hermes session with memory disabled.
- **ECGFounder**: A pre-trained 12-lead ECG foundation model. Its inference head is trained on PTB-XL folds 1–7. During the prototype phase, all calls go to a placeholder that returns a fixed probability (0.5 for all findings) and is clearly marked `# PLACEHOLDER`.
- **Gemini Decision**: Google's decision model (`gemini-decision-2` by default, one setting: `DECISION_MODEL`). Called only by `scripts/precompute.py`, through `ecg_guardian/decision.py`.
- **Finding**: One of three binary conditions: AVB1 (1st-degree AV block), IRBBB (incomplete RBBB), STD (ST depression).
- **SKILL.md**: A short Markdown file at `.hermes/skills/<finding>/SKILL.md` (each finding has its own subdirectory) that tells Hermes what evidence to weight when it decides. Hermes reads this file via injected context in the system prompt; it cannot write it.
- **Tool**: A callable exposed to Hermes as a plugin. Only `ecgfounder` and `decide` are allowed.
- **Verdict**: Hermes's output for one ECG and one finding. One of: `yes`, `no`, `not_sure`.
- **Hermes Probability (`hermes_prob`)**: The float in [0, 1] that Hermes returns alongside its verdict for each ECG/finding. Used as the score for AUROC computation; the escalated label is never used for AUROC.
- **Learning Loop**: The script `scripts/learning_loop.py`. It drives a balanced batch from fold 8 through Hermes, reveals correct labels with measurements and tool probabilities, asks Hermes to propose one SKILL.md change per finding, then validates on a fixed stratified sample from fold 9.
- **Fold 8**: PTB-XL stratified fold 8 (2,179 ECGs). Used for the learning batch.
- **Fold 9**: PTB-XL stratified fold 9 (2,183 ECGs). Used exclusively to validate SKILL.md changes. Results from fold 9 are labelled "validation — not for publication".
- **Fold 10**: PTB-XL stratified fold 10. Sealed final evaluation fold. Touched once, only with `--final`.
- **Cardiologist (simulated)**: When Hermes says `not_sure`, the PTB-XL ground-truth label for that ECG/finding is used as the final answer.
- **ecg_tools_plugin**: `scripts/ecg_tools_plugin/`. Defines and registers the two tools Hermes receives as a Hermes plugin. Reads all measurements and probabilities from the cache file; uses only the Python standard library, `hermes_sdk`, and `AIAgent`.
- **precompute.py**: `scripts/precompute.py`. Runs in the project `.venv`. Loads PTB-XL data, computes measurements via `ecg_guardian`, obtains probabilities from ECGFounder and Gemini Decision, and writes a label-free JSON cache for a specified fold set.
- **run_hermes.py**: `scripts/run_hermes.py`. Runs in the Hermes Python environment. Reads the cache file, drives one Hermes session per ECG/finding, and writes verdicts to a JSONL file. Does not import `ecg_guardian`, `pandas`, or any project-specific module.
- **Prototype batch**: For the learning loop, 10 ECGs with the finding present and 10 ECGs with the finding absent, drawn from fold 8 with a configurable random seed (default 42), presented to Hermes in random order.
- **Dry-run mode**: Active when `--dry-run` is passed. Allows the learning loop and comparison script to run when ECGFounder is a placeholder. Output goes to `results/dry_run/` instead of `results/hermes/`.
- **Escalation rate**: Fraction of ECGs for which Hermes returned `not_sure` for a given finding.
- **Mistakes avoided**: Number of `not_sure` rows where the cardiologist's label differs from Hermes's most likely verdict (i.e., `yes` if `hermes_prob` ≥ 0.5, else `no`).

## Requirements

### Requirement 1: Tool Interface

**User Story:** As a developer, I want Hermes to call exactly two tools so that its decision process is auditable and isolated from raw data.

#### Acceptance Criteria

1. THE `ecg_tools` Plugin SHALL expose exactly two callable tools: `ecgfounder` and `decide`.
2. WHEN `ecgfounder` is called with an integer ECG ID, THE `ecg_tools` Plugin SHALL return a Python dict with one probability per finding (`avb1`, `irbbb`, `std`), each a float in [0, 1].
3. IF the ECGFounder model is not available, THEN THE `ecg_tools` Plugin SHALL execute a placeholder implementation that returns `{"avb1": 0.5, "irbbb": 0.5, "std": 0.5}` and that is marked with a `# PLACEHOLDER` comment at the top of the placeholder function.
4. WHEN `decide` is called with an ECG ID and a finding name, THE `ecg_tools` Plugin SHALL return the pre-computed `decide_prob` from the cache. It SHALL NOT call any model.
5. THE `scripts/precompute.py` script SHALL send Gemini Decision: `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `st_mv`, `rr_cv` and the ECGFounder probabilities, each as a number or `"not measurable"`. A placeholder ECGFounder value SHALL be left out.
6. THE `decide` Tool SHALL reject any ECG ID other than the one currently being evaluated by the active Hermes session; IF a different ECG ID is passed, THEN THE `decide` Tool SHALL return an error string to Hermes rather than raising an exception.
7. IF an ECG ID passed to `ecgfounder` or `decide` is not present in the cache loaded at plugin initialisation, THEN THE `ecg_tools` Plugin SHALL raise a `ValueError` with a message naming the missing ID.
8. IF any of the numeric measurements (`qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `rr_cv`) is NaN for a given ECG, THEN THE `decide` Tool SHALL pass the string `"not measurable"` for that measurement instead of a number, and both Hermes and Gemini Decision SHALL receive this string in place of the missing value.
9. THE `decide` Tool SHALL compute `st_mv` as the lowest (most negative) ST deviation across all leads except aVR; IF that value is NaN after excluding aVR, THEN `st_mv` SHALL be passed as `"not measurable"`.

### Requirement 2: Hermes Agent Configuration

**User Story:** As a developer, I want Hermes configured to use only its two tools so that it cannot access data, labels, or external services that would compromise the experiment.

#### Acceptance Criteria

1. THE Hermes Plugin Configuration SHALL register `ecgfounder` and `decide` as a Hermes plugin in `scripts/ecg_tools_plugin/` without modifying any file inside `C:\KIRO-project\hermes-agent`; Hermes core code SHALL remain untouched.
2. THE Hermes Plugin Configuration SHALL disable all tools except `ecgfounder` and `decide`, including file, terminal, web, browser, and computer_use; IF Hermes invokes any disabled tool, THEN THE Hermes Plugin Configuration SHALL return an error response indicating the tool is unavailable and SHALL NOT execute the requested action.
3. THE Hermes Plugin Configuration SHALL grant Hermes read access to `.hermes/skills/avb1/SKILL.md`, `.hermes/skills/irbbb/SKILL.md`, and `.hermes/skills/std/SKILL.md` only through injected context in the system prompt; Hermes SHALL NOT have direct filesystem access to any path.
4. WHEN a Hermes session is initialised for an ECG/finding evaluation, THE Hermes Plugin Configuration SHALL load the content of the relevant finding's SKILL.md and inject it into the system prompt via plugin configuration, so Hermes can reference skill content without invoking a file tool.
5. WHEN a Hermes session is initialised for an ECG/finding evaluation, THE Hermes Plugin Configuration SHALL create a new session with memory disabled so that no context from a prior ECG or finding evaluation is carried over.
6. THE Hermes Plugin Configuration SHALL set the working data fold to fold 8 for all learning-loop runs and SHALL NOT include PTB-XL label columns in any `ecgfounder` tool response, injected context, or system prompt visible to Hermes.
7. WHEN Hermes is initialised for a specific ECG, IF any measurement passed in the system prompt or tool response is `"not measurable"`, THEN THE system prompt SHALL state that this measurement could not be computed and Hermes SHALL treat it as uninformative evidence for that finding.
8. THE `ecg_tools_plugin/` plugin SHALL be installed by copying `scripts/ecg_tools_plugin/` to `%HERMES_HOME%\plugins\ecg_tools` (specifically `C:\KIRO-project\hermes-home\plugins\ecg_tools`); no symlinks SHALL be used; the copy SHALL be performed by `scripts/install_plugin.py`.
9. THE `ecg_tools_plugin/` plugin SHALL read measurements and probabilities exclusively from the cache file; Gemini Decision's `decide_prob` is pre-computed in the project `.venv` by `precompute.py` and read from the cache by the plugin; the plugin SHALL NOT call Gemini Decision at plugin import time or during any Hermes session.
10. THE `ecg_tools_plugin/` plugin SHALL use only the Python standard library, `hermes_sdk`, and `AIAgent`; it SHALL NOT import `ecg_guardian` or `pandas`.

### Requirement 3: SKILL.md Files

**User Story:** As a researcher, I want one SKILL.md per finding so that Hermes's reasoning strategy for each finding is explicit, versioned, and separately improvable.

#### Acceptance Criteria

1. IF Hermes has not yet been run, THEN THE Repository SHALL contain a SKILL.md file at each of `.hermes/skills/avb1/SKILL.md`, `.hermes/skills/irbbb/SKILL.md`, and `.hermes/skills/std/SKILL.md`.
2. WHEN a SKILL.md file is created or updated, THE SKILL.md File SHALL contain four named sections: a plain-language definition of the finding, the measurement names and values that most strongly indicate presence, the measurement names and values that most strongly indicate absence, and a numeric threshold or explicit decision rule that determines which side prevails.
3. IF a SKILL.md file references a measurement, THEN THE SKILL.md File SHALL use the measurement name exactly as it appears in `ecg_guardian` output (e.g. `pr_ms`, `v1_late_r`, `st_mv`).
4. THE SKILL.md Files SHALL NOT contain PTB-XL fold numbers, patient identifiers, or class label values (whether numeric codes or string labels such as "AVB1" assigned by the dataset).
5. WHEN a SKILL.md file is first created, THE Repository SHALL keep an immutable copy at `.hermes/skills/<finding>/SKILL.md.orig`; this file is never overwritten by the learning loop.

### Requirement 4: Verdict Output

**User Story:** As a researcher, I want Hermes's verdict for each ECG and finding to be recorded in a structured file so that results are reproducible and comparable.

#### Acceptance Criteria

1. WHEN Hermes finishes evaluating one ECG/finding, THE Verdict Output SHALL be appended to a JSONL file with one object per line containing: `ecg_id` (int), `finding` (str), `verdict` (`yes`/`no`/`not_sure`), `hermes_prob` (float from parsing Hermes's text response, in [0, 1]), `ecgfounder_prob` (float read from the cache, NOT from Hermes's text), `decide_prob` (float read from the cache, NOT from Hermes's text), `model` (the Hermes model name string), and `both_tools_called` (bool: true if the tool log shows both `ecgfounder` and `decide` were invoked in this session).
2. THE Verdict Output File SHALL be written to `results/hermes/<run_name>.jsonl`, where `run_name` is the value supplied by the caller at the start of the run (e.g., via CLI argument or configuration).
3. WHEN Hermes returns `not_sure` for a finding, THE Verdict Output SHALL record the PTB-XL ground-truth label for that row as `escalated_label` (int, 0 or 1); for rows where the verdict is `yes` or `no`, the `escalated_label` field SHALL be omitted from the object.
4. WHILE a run is in progress, THE Verdict Output SHALL NOT be read back by Hermes; each object is written after its ECG is evaluated and before the next ECG is evaluated.
5. IF Hermes's text response cannot be parsed to extract a verdict and probability, THEN `run_hermes.py` SHALL retry the conversation once with the same session; IF the retry also fails, THEN THE Verdict Output SHALL record `verdict` as `"failed"` and `hermes_prob` as `null`, and THE run SHALL continue to the next ECG.
6. WHEN a run completes, `run_hermes.py` SHALL print the count of ECGs that were recorded as `"failed"` to stdout.

### Requirement 5: Learning Loop

**User Story:** As a researcher, I want a learning loop script so that Hermes can propose and validate SKILL.md improvements without touching fold 10.

#### Acceptance Criteria

1. WHEN `scripts/learning_loop.py` is run, THE Learning Loop SHALL build a per-finding prototype batch by sampling 10 ECGs with the finding present and 10 ECGs with the finding absent from fold 8, using a configurable random seed (default 42), and SHALL present them to Hermes in random order; THE Learning Loop SHALL NOT disclose the class balance to Hermes in any prompt or context.
2. WHEN labels have been revealed, THE Learning Loop SHALL send Hermes one prompt per finding that contains, for each ECG in the batch: the ECG's numeric measurements (`qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `st_mv`, `rr_cv`), the `ecgfounder_prob` and `decide_prob` from that ECG's evaluation, Hermes's verdict and `hermes_prob`, and the correct PTB-XL label; THE Learning Loop SHALL request exactly one proposed change to that finding's SKILL.md expressed as a complete file replacement; IF Hermes returns a response that is not a complete file replacement, THEN THE Learning Loop SHALL treat the proposal as invalid and apply the same discard behaviour as AC 6.
3. THE Learning Loop SHALL select the fold 9 validation sample for each finding once, using a configurable seed (default 42) to draw 50 ECGs with the finding present and 100 without (both counts configurable), and SHALL save the selected ECG IDs to `results/hermes/fold9_sample_<finding>.json`; subsequent validation runs for the same finding SHALL reuse the saved sample rather than re-drawing.
4. THE Learning Loop SHALL compute and save the baseline AUROC for each finding on the fold 9 sample defined in AC 3 to `results/hermes/baseline_<finding>.json` before any SKILL.md proposal is evaluated; THE Learning Loop SHALL also record the MD5 hash of the SKILL.md file used to produce that baseline in the same JSON object under the key `skill_md5`; IF the file already exists, THE Learning Loop SHALL load it rather than recompute.
5. THE Learning Loop SHALL write each proposed SKILL.md replacement to a uniquely named temporary file and SHALL NOT overwrite the production SKILL.md before fold 9 validation passes for that proposal.
6. WHEN validating a proposed SKILL.md change, THE Learning Loop SHALL run Hermes on the fixed fold 9 sample, record wall-clock elapsed time and estimated API cost (token counts × configured price), and compare AUROC against the saved baseline; a proposed change is accepted only when the new AUROC exceeds the baseline by more than 0.02 AND the paired bootstrap 95% CI of the AUROC difference (1000 resamples) has its lower bound above 0.
6a. WHEN a proposed SKILL.md change is accepted, THE Learning Loop SHALL overwrite `baseline_<finding>.json` with the new AUROC and the MD5 hash of the accepted SKILL.md, so the new baseline tracks the current production file.
6b. WHEN producing the `hermes_before` arm, THE Learning Loop SHALL run Hermes using `.hermes/skills/<finding>/SKILL.md.orig` for each finding, so the before-state is always the original hand-authored version regardless of any accepted updates.
7. IF a proposed SKILL.md change does not meet the acceptance criteria in AC 6, THEN THE Learning Loop SHALL delete the temporary file and retain the existing production SKILL.md unchanged.
8. THE Learning Loop SHALL allow at most 3 SKILL.md proposals per finding per run; IF all 3 proposals are rejected, THE Learning Loop SHALL log that no improvement was found for that finding, retain the existing SKILL.md, and continue to the next finding.
9. WHEN a fold 9 validation run completes, THE Learning Loop SHALL write a summary JSON to `results/hermes/learning_loop_<finding>_<timestamp>.json` containing exactly the fields: `finding` (string), `baseline_auroc` (float, rounded to 4 decimal places), `new_auroc` (float, rounded to 4 decimal places), `accepted` (boolean), `n_ecgs_fold8` (integer, count of ECGs evaluated in the prototype batch), `n_ecgs_fold9` (integer, count of ECGs used in fold 9 validation), `elapsed_seconds` (float), `estimated_cost_usd` (float); IF the file cannot be written, THE Learning Loop SHALL log an error message indicating the target path and reason, and exit with a non-zero status code.
10. IF ECGFounder is a placeholder (returns constant 0.5) and `--dry-run` is not present in the CLI arguments, THEN THE Learning Loop SHALL print an error message and exit with a non-zero status code without evaluating any ECG.
11. IF `--dry-run` is present, THEN THE Learning Loop SHALL write all output files to `results/dry_run/` instead of `results/hermes/`.

### Requirement 6: Comparison Experiment

**User Story:** As a researcher, I want a script that compares ECGFounder alone, Hermes before learning, and Hermes after learning so that the value of the agent layer is measurable.

#### Acceptance Criteria

1. THE Comparison Script SHALL evaluate four arms on the fixed fold 9 sample (defined in Req 5 AC 3): `ecgfounder_only` (scored on `ecgfounder_prob`), `decision_only` (scored on `decide_prob` already logged in the JSONL output), `hermes_before` (scored on `hermes_prob` from the run before any learning-loop update), and `hermes_after` (scored on `hermes_prob` from the run after all accepted learning-loop updates); results from this fold 9 run SHALL be labelled "validation — not for publication"; WHEN `--final` is passed, THE Comparison Script SHALL run the same four arms on fold 10 and treat those results as the definitive comparison.
2. THE Comparison Script SHALL compute AUROC for each arm and finding using 1000 bootstrap resamples; for `decision_only` it reads `decide_prob` from the JSONL verdict file; for all other arms it reads the arm-specific probability field (`ecgfounder_prob` for `ecgfounder_only`, `hermes_prob` for `hermes_before` and `hermes_after`); THE Comparison Script SHALL report the resulting 95% confidence interval via the `bootstrap_ci` function from `scripts/run_feasibility.py`.
2a. THE Comparison Script SHALL score all four fold 9 arms exclusively on the ECG IDs from the fixed fold 9 sample already saved at `results/hermes/fold9_sample_<finding>.json` (defined in Req 5 AC 3).
2b. WHEN `--final` is passed, THE Comparison Script SHALL draw a fold 10 sample per finding using the same sizes and seed as the fold 9 sample (50 present, 100 absent, seed from config), save it to `results/hermes/fold10_sample_<finding>.json` on first run and reuse it on subsequent runs, then evaluate all four arms on that sample and write `results/hermes/comparison_fold10.csv`.
3. THE Comparison Script SHALL include two additional summary columns per arm and finding in its output: `escalation_rate` (fraction of ECGs for which Hermes returned `not_sure`) and `mistakes_avoided` (number of `not_sure` rows where the cardiologist's label differs from Hermes's most likely verdict, defined as `yes` if `hermes_prob` ≥ 0.5, else `no`).
4. WHEN the ECGFounder module returns a constant probability of 0.5 for all samples, THE Comparison Script SHALL print a warning message indicating that ECGFounder results are placeholder values and must not be reported, before writing any output file.
5. THE Comparison Script SHALL write fold 9 results to `results/hermes/comparison_fold9.csv` with columns: `arm`, `finding`, `auroc`, `auroc_lo`, `auroc_hi`, `n_pos`, `escalation_rate`, `mistakes_avoided`; WHEN `--final` is passed, THE Comparison Script SHALL additionally write fold 10 results to `results/hermes/comparison_fold10.csv` with the same columns.
6. IF the target fold is 10 and `--final` is not present in the command-line arguments, THEN THE Comparison Script SHALL print an error message indicating that fold 10 requires the `--final` flag and exit with a non-zero exit code without writing any output file.
7. IF ECGFounder is a placeholder and `--dry-run` is not present in the CLI arguments, THEN THE Comparison Script SHALL print an error message and exit without writing any output file.
8. IF `--dry-run` is present, THEN THE Comparison Script SHALL write all output files to `results/dry_run/` instead of `results/hermes/`.

### Requirement 7: Data Discipline

**User Story:** As a researcher, I want the data-split rules enforced in code so that Hermes can never learn from evaluation data.

#### Acceptance Criteria

1. THE `precompute.py` script SHALL accept a non-empty set of allowed `strat_fold` integers at construction time and SHALL treat that set as immutable for the lifetime of the run; it SHALL load ECG signals and all non-label columns of `ptbxl_database.csv` only for ECGs whose `strat_fold` value is a member of that set.
2. IF an ECG ID whose `strat_fold` value is not in the allowed set is requested during precomputation, THEN THE `precompute.py` script SHALL raise a `ValueError` before writing any cache entry for that ECG.
3. WHEN the learning loop runs, THE Learning Loop SHALL invoke `precompute.py` (or use a cache produced by `precompute.py`) with the allowed set `{8}` and SHALL pass only the ECG IDs from that cache to Hermes.
4. WHEN fold 9 validation runs, THE Learning Loop SHALL invoke `precompute.py` (or use a cache produced by `precompute.py`) with the allowed set `{9}` and SHALL pass only the ECG IDs from that cache to Hermes.
5. IF the `--final` CLI flag is absent from the run invocation, THEN THE System SHALL NOT produce a cache with a fold set that contains `10`, and any such attempt SHALL raise a `ValueError`.
6. THE `precompute.py` script SHALL NOT write any column classified as a label in `ptbxl_database.csv` to the cache, including `scp_codes`, `af`, `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`, `extra_beats`, `pacemaker`, and `strat_fold`.
7. THE `precompute.py` script SHALL enforce fold isolation: it SHALL NOT include ECGs from folds outside the allowed set in the cache, and it SHALL NOT write any label column to the cache.

### Requirement 8: Precompute Cache

**User Story:** As a developer, I want a precompute script to separate PTB-XL data access from Hermes evaluation so that the Hermes environment never needs `ecg_guardian`, `pandas`, or the label file.

#### Acceptance Criteria

1. THE `scripts/precompute.py` script SHALL run in the project `.venv` and SHALL write one JSON cache file per ECG (or one file containing all ECGs for the allowed fold) containing, for each ECG and each finding: `ecg_id` (int), `finding` (str), `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `st_mv`, `rr_cv` (each a float or the string `"not measurable"`), `ecgfounder_prob` (float), and `decide_prob` (float from Gemini Decision).
2. THE Cache File SHALL contain no label columns (`scp_codes`, `af`, `strat_fold`, or any other label).
3. WHEN `scripts/run_hermes.py` runs, it SHALL read measurements and probabilities exclusively from the cache file; it SHALL NOT import `ecg_guardian`, `pandas`, or any project-specific module.
4. THE `scripts/ecg_tools_plugin/` plugin SHALL read from the cache; it SHALL use only the Python standard library, `hermes_sdk`, and `AIAgent`; it SHALL NOT import `ecg_guardian` or `pandas`.
5. WHEN `scripts/learning_loop.py` runs, it SHALL invoke `run_hermes.py` as a subprocess (not import it), passing the cache path; all label access, `escalated_label` lookup, AUROC computation, and scoring SHALL run in the project `.venv` after the subprocess completes.
6. THE `scripts/compare.py` script SHALL run in the project `.venv`; it SHALL read Hermes verdicts from JSONL files and join them with labels loaded in the project `.venv`.
