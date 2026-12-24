# Design Document

## Overview

The ECG Hermes Agent adds an agentic decision layer on top of the existing ECG Guardian pipeline. A Hermes user plugin exposes two tools — `ecgfounder` (placeholder) and `decide` (Jev-backed) — to a Hermes `AIAgent` that evaluates one ECG/finding pair per session. A learning loop refines per-finding SKILL.md files using fold 8 data and validates improvements on a fixed fold 9 sample. A comparison script measures four arms against that fixed sample.

## Architecture

```
scripts/
  ecg_tools_plugin/   ← Hermes user plugin (Plugin object + two tools)
    __init__.py
    tools.py
  run_hermes.py       ← drives evaluation of ECGs across folds/findings
  learning_loop.py    ← proposes and validates SKILL.md updates
  compare.py          ← four-arm AUROC comparison

.hermes/skills/
  avb1/SKILL.md       ← reasoning guide for 1st-degree AV block
  irbbb/SKILL.md      ← reasoning guide for incomplete RBBB
  std/SKILL.md        ← reasoning guide for ST depression

results/
  hermes/             ← JSONL verdicts, fold samples, learning loop summaries
  dry_run/            ← same layout, used when --dry-run is active
```

## Components and Interfaces

### `scripts/ecg_tools_plugin/__init__.py`
Creates `plugin = Plugin()` from `hermes_sdk`; imports and re-exports the two tool functions decorated with `@plugin.tool()`.

### `scripts/ecg_tools_plugin/tools.py`
Houses `EcgTools` (data-access class) and the two tool functions. `EcgTools` accepts an immutable set of allowed `strat_fold` integers at construction, loads `ptbxl_database.csv` and ECG signals only for ECGs in those folds, and exposes numeric measurements without label columns.

### `scripts/run_hermes.py`
Iterates over ECG IDs and findings; for each pair, builds a system prompt, creates one `AIAgent` session, calls `agent.run_conversation(prompt)`, parses the response for verdict and probability, and appends a JSONL record.

### `scripts/learning_loop.py`
Builds a balanced fold 8 batch, evaluates it via `run_hermes.py` logic, reveals labels, asks Hermes to propose a SKILL.md replacement, validates on the fixed fold 9 sample, and accepts or discards based on AUROC improvement criteria.

### `scripts/compare.py`
Reads JSONL verdict files for four arms and the fixed fold 9 sample, computes per-finding AUROC with bootstrap CI, and writes `comparison_fold9.csv`. Accepts `--final` to run fold 10.

### `.hermes/skills/<finding>/SKILL.md`
One file per finding. Contains: definition, measurements that indicate presence, measurements that indicate absence, and an explicit decision rule. Created with an immutable `.orig` copy.

## Data Models

**JSONL verdict record** (one line per ECG/finding):
```
ecg_id: int
finding: str           # "avb1" | "irbbb" | "std"
verdict: str           # "yes" | "no" | "not_sure"
hermes_prob: float     # [0.0, 1.0]
ecgfounder_prob: float # [0.0, 1.0]
decide_prob: float     # [0.0, 1.0]
model: str
escalated_label: int   # 0 or 1; present only when verdict == "not_sure"
```

**Learning loop summary JSON** (one file per finding per run):
```
finding, baseline_auroc, new_auroc, accepted,
n_ecgs_fold8, n_ecgs_fold9, elapsed_seconds, estimated_cost_usd
```

**Fold sample JSON**: list of ECG IDs saved to `results/hermes/fold9_sample_<finding>.json` on first draw; reused on subsequent runs.

**Baseline JSON**: `{"auroc": float, "skill_md5": str}`; updated on accepted proposal.

## Plugin Wiring

**Installation**: The plugin is installed as a Hermes user plugin. On first run, `run_hermes.py` creates a symlink (or directory copy on Windows) from `~/.hermes/plugins/ecg_tools` to `scripts/ecg_tools_plugin/`. This keeps the source of truth in the workspace and leaves the Hermes repo untouched.

**`AIAgent` configuration per session**:
```python
agent = AIAgent(
    model=MODEL,
    skip_memory=True,
    ephemeral_system_prompt=skill_and_measurements_prompt,
    enabled_toolsets=["ecg_tools"],   # plugin's toolset name
    disabled_toolsets=["terminal", "file", "web", "browser",
                       "computer_use", "memory"],
    quiet_mode=True,
)
```

**System prompt content** (via `ephemeral_system_prompt`): SKILL.md content for the current finding, the ECG's numeric measurements (or `"not measurable"` for NaN fields), and an instruction that any `"not measurable"` measurement should be treated as uninformative evidence.

## Tool Contracts

### `ecgfounder(ecg_id: int) -> dict`
- Verifies `ecg_id` is in the loaded fold set; raises `ValueError` naming the ID if not.
- Returns `{"avb1": float, "irbbb": float, "std": float}` with each value in `[0.0, 1.0]`.
- When the real model is unavailable, the placeholder function returns `{"avb1": 0.5, "irbbb": 0.5, "std": 0.5}` and is marked with a `# PLACEHOLDER` comment at its top.

### `decide(ecg_id: int, finding: str, ecgfounder_prob: float) -> float`
- Retrieves morphology measurements via `ecg_guardian.morphology.morphology()` and `lead_measures()`, plus `rr_cv` from `features.rhythm_window_features()`.
- Computes `st_mv` as `min(lead_measures["st_mv"][i] for i in range(12) if LEADS[i] != "aVR")`; uses `"not measurable"` if that minimum is NaN.
- For any of `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `rr_cv` that is NaN, passes `"not measurable"` to Jev.
- Calls `AsyncTypeSafeClient` with the measurements dict and `ecgfounder_prob`; returns Jev's probability as a float in `[0.0, 1.0]`.

## Data Flow — One ECG/Finding Evaluation

1. `run_hermes.py` selects an `(ecg_id, finding)` pair from the allowed fold.
2. Load `SKILL.md` for the finding; retrieve numeric measurements from `EcgTools`.
3. Build `ephemeral_system_prompt` with SKILL.md content, measurements (NaN → `"not measurable"`), and task instructions.
4. Instantiate `AIAgent` with `skip_memory=True`, the system prompt, and the toolset configuration above.
5. Call `agent.run_conversation(prompt)` where `prompt` asks for a verdict (`yes`/`no`/`not_sure`) and a probability.
6. Parse `verdict` and `hermes_prob` from the response; if `verdict == "not_sure"`, look up the PTB-XL ground-truth label as `escalated_label`.
7. Append the JSONL record to `results/hermes/<run_name>.jsonl` before processing the next ECG.

## Learning Loop Flow

1. Initialise `EcgTools` with allowed set `{8}`.
2. Per finding: draw 10 present + 10 absent ECGs from fold 8 (seed configurable, default 42); shuffle.
3. Run each ECG through the evaluation flow (steps 1–7 above); collect verdicts without disclosing class balance.
4. Compute or load the baseline AUROC from `results/hermes/baseline_<finding>.json` (also stores `skill_md5`).
5. Draw or load the fixed fold 9 sample (`fold9_sample_<finding>.json`; 50 present, 100 absent, seed 42).
6. Reveal labels: send Hermes one prompt per finding with measurements, probs, verdict, and correct label; request one complete SKILL.md replacement.
7. Write the proposed SKILL.md to a uniquely named temporary file (never overwriting production until accepted).
8. Re-run Hermes on the fold 9 sample using the proposed SKILL.md; compute new AUROC.
9. Accept if `new_auroc - baseline > 0.02` **and** the paired bootstrap 95% CI lower bound (1000 resamples) is above 0; reject and delete the temp file otherwise.
10. On acceptance: overwrite production SKILL.md, update `baseline_<finding>.json` with new AUROC and MD5.
11. Allow at most 3 proposals per finding per run; write summary JSON on completion.
12. If `--dry-run` absent and ECGFounder is a placeholder, exit with non-zero status before evaluating any ECG.

## Comparison

Four arms evaluated on the fixed fold 9 sample (`fold9_sample_<finding>.json`):

| Arm | Probability field |
|-----|------------------|
| `ecgfounder_only` | `ecgfounder_prob` |
| `jev_only` | `decide_prob` |
| `hermes_before` | `hermes_prob` (run with `.hermes/skills/<finding>/SKILL.md.orig`) |
| `hermes_after` | `hermes_prob` (run after all accepted learning-loop updates) |

- AUROC computed with 1000 bootstrap resamples via `bootstrap_ci` from `run_feasibility.py`.
- Output columns: `arm`, `finding`, `auroc`, `auroc_lo`, `auroc_hi`, `n_pos`, `escalation_rate`, `mistakes_avoided`.
- Results written to `results/hermes/comparison_fold9.csv`; fold 10 requires `--final` and writes `comparison_fold10.csv`.
- If ECGFounder is a placeholder and `--dry-run` is absent, the script prints a warning and exits without writing output.

## Data Discipline

`EcgTools` enforces fold isolation at construction:

- Accepts a non-empty `frozenset` of `strat_fold` integers; treated as immutable for the instance lifetime.
- Loads only rows whose `strat_fold` is in the allowed set.
- Raises `ValueError` (naming the ID) for any request whose `strat_fold` is not in the set, before returning any data.
- Excludes all label columns from every return value: `scp_codes`, `af`, `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`, `extra_beats`, `pacemaker`, `strat_fold`.
- Attempting to construct `EcgTools` with fold 10 in the allowed set raises `ValueError` unless `--final` is present.
- Learning loop uses allowed set `{8}`; fold 9 validation uses allowed set `{9}`; each is a separate instance.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: `ecgfounder` output is a valid probability dict

*For any* valid ECG ID in the allowed fold, `ecgfounder` returns a dict with exactly the keys `{"avb1", "irbbb", "std"}` and every value is a float in `[0.0, 1.0]`.

**Validates: Requirements 1.2**

### Property 2: `decide` output is a valid probability

*For any* valid ECG ID, finding name, and ECGFounder probability (with Jev mocked to return a valid value), `decide` returns a float in `[0.0, 1.0]`.

**Validates: Requirements 1.5**

### Property 3: `decide` payload completeness and NaN handling

*For any* valid ECG ID, the dict passed to Jev by `decide` contains exactly the keys `{qrs_ms, pr_ms, axis_deg, v1_late_r, st_mv, rr_cv, ecgfounder_prob}`; each value is either a finite float or the string `"not measurable"`, and the value is `"not measurable"` if and only if the underlying measurement is NaN.

**Validates: Requirements 1.6, 1.8**

### Property 4: `st_mv` is the minimum non-aVR lead value

*For any* 12-element array of per-lead ST values, `st_mv` equals the minimum of the values at the 11 indices that are not aVR (index 3); if that minimum is NaN (all non-aVR values are NaN), the result is `"not measurable"`.

**Validates: Requirements 1.9**

### Property 5: JSONL records contain all required fields with valid types

*For any* completed ECG/finding evaluation, the written JSONL object contains `ecg_id` (int), `finding` (str), `verdict` in `{"yes", "no", "not_sure"}`, `hermes_prob` in `[0.0, 1.0]`, `ecgfounder_prob` in `[0.0, 1.0]`, `decide_prob` in `[0.0, 1.0]`, and `model` (str); `escalated_label` is present if and only if `verdict == "not_sure"`.

**Validates: Requirements 4.1, 4.3**

### Property 6: Fold isolation rejects out-of-set ECG IDs

*For any* ECG ID whose `strat_fold` is not in the `EcgTools` instance's allowed set, calling `ecgfounder` or `decide` raises `ValueError` before returning any data.

**Validates: Requirements 7.2**

## Error Handling

- **Missing ECG ID**: `ValueError` with the ID in the message, raised before any data is returned.
- **Out-of-fold ECG ID**: `ValueError` before any data is returned.
- **NaN measurements**: replaced with `"not measurable"` string in the Jev payload and system prompt; never causes a crash.
- **Invalid SKILL.md proposal**: treated as a rejected proposal; temp file deleted, production file unchanged.
- **Failed summary JSON write**: log error with target path and reason, exit with non-zero status.
- **Placeholder ECGFounder without `--dry-run`**: print error and exit with non-zero status before evaluating any ECG.
- **`--final` absent when fold 10 requested**: print error and exit with non-zero status.

## Testing Strategy

**Unit tests** cover specific examples and edge cases:
- Plugin registers exactly two tools with the correct names.
- Placeholder `ecgfounder` returns the fixed dict and has the `# PLACEHOLDER` comment.
- `EcgTools` construction with fold 10 raises `ValueError` without `--final`.
- Out-of-fold ECG ID raises `ValueError` from both tools.
- Learning loop summary JSON write failure exits with non-zero status.

**Property-based tests** (using [Hypothesis](https://hypothesis.readthedocs.io/en/latest/), minimum 100 iterations each):
- Property 1: `ecgfounder` output validity — generate ECG IDs from the allowed fold.
  *Feature: ecg-hermes-agent, Property 1: ecgfounder output is a valid probability dict*
- Property 2: `decide` output range — generate (ecg_id, finding, prob) triples with mocked Jev.
  *Feature: ecg-hermes-agent, Property 2: decide output is a valid probability*
- Property 3: `decide` payload completeness and NaN handling — generate ECGs with varying NaN patterns in morphology output.
  *Feature: ecg-hermes-agent, Property 3: decide payload completeness and NaN handling*
- Property 4: `st_mv` computation — generate 12-element float arrays with arbitrary NaN patterns.
  *Feature: ecg-hermes-agent, Property 4: st_mv is the minimum non-aVR lead value*
- Property 5: JSONL record fields — generate (verdict, probs, model) tuples and assert field presence/types after writing.
  *Feature: ecg-hermes-agent, Property 5: JSONL records contain all required fields with valid types*
- Property 6: Fold isolation — generate ECG IDs from folds outside the allowed set and assert ValueError.
  *Feature: ecg-hermes-agent, Property 6: Fold isolation rejects out-of-set ECG IDs*
