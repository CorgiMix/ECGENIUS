# Implementation Plan: ECG Hermes Agent

## Overview

Implement the agentic decision layer on top of the existing ECG Guardian pipeline. A Hermes plugin exposes two tools to an AIAgent that evaluates one ECG/finding pair per session. A learning loop refines per-finding SKILL.md files and a comparison script measures four arms. The tasks follow a bottom-up order: wire-up proof first, then plugin skeleton, installer, skill files, helpers, precompute, evaluation runner, learning loop, comparison, and final isolation tests.

## Tasks

- [ ] 1. Smoke test: Hermes calls both tools
  - Write `tests/test_plugin_smoke.py`
  - Build a minimal fake cache JSON for one ECG (`ecg_id=1`) covering all three findings (`avb1`, `irbbb`, `std`)
  - Add `scripts/ecg_tools_plugin/` to `sys.path` so no install step is needed
  - Instantiate `AIAgent` with `skip_memory=True`, the plugin toolset enabled, all built-in toolsets disabled, and a stub SKILL.md system prompt
  - Call `run_conversation` asking for a verdict; assert both `ecgfounder` and `decide` were called and the response is parseable
  - No ECGFounder model, Jev API key, or PTB-XL data required
  - _Requirements: 1.1, 1.2, 1.4, 2.1, 2.5_

- [ ] 2. Hermes plugin skeleton
  - [ ] 2.1 Create `scripts/ecg_tools_plugin/__init__.py` and `scripts/ecg_tools_plugin/tools.py`
    - Register `ecgfounder` and `decide` using `hermes_sdk.Plugin` and `@plugin.tool()`
    - Load cache dict at import time
    - `ecgfounder` placeholder returns `{"avb1": 0.5, "irbbb": 0.5, "std": 0.5}` with a `# PLACEHOLDER` comment at the top of the function
    - `decide` returns 0.5 (no Jev call yet); rejects a foreign `ecg_id` with an error string; raises `ValueError` for an `ecg_id` not in cache
    - Imports only the Python standard library, `hermes_sdk`, and `AIAgent` — never `ecg_guardian` or `pandas`
    - _Requirements: 1.1, 1.2, 1.3, 1.6, 1.7, 2.10_

  - [ ]* 2.2 Write unit tests for plugin tools
    - **Property 1: `ecgfounder` placeholder output** — parametric pytest: several ECG IDs from fake cache → returns `{"avb1":0.5,"irbbb":0.5,"std":0.5}`
    - **Validates: Requirements 1.3**
    - `decide` rejects a foreign `ecg_id`; both tools raise `ValueError` for an `ecg_id` not in cache
    - _Requirements: 1.3, 1.6, 1.7_

- [ ] 3. Plugin installer
  - Create `scripts/install_plugin.py`
  - Copies `scripts/ecg_tools_plugin/` to `C:\KIRO-project\hermes-home\plugins\ecg_tools` using `shutil.copytree` with overwrite; no symlinks
  - Prints source and destination paths; idempotent on repeated runs
  - _Requirements: 2.8_

- [ ] 4. SKILL.md files
  - Create `.hermes/skills/avb1/SKILL.md`, `.hermes/skills/irbbb/SKILL.md`, `.hermes/skills/std/SKILL.md`
  - Each file contains four named sections: definition of the finding, measurements indicating presence (with values), measurements indicating absence (with values), and a numeric decision rule
  - Measurement names must match `ecg_guardian` output exactly (`pr_ms`, `v1_late_r`, `st_mv`, etc.)
  - No PTB-XL fold numbers, patient identifiers, or label values in any file
  - Copy each file to `SKILL.md.orig` in the same directory (immutable originals, never overwritten by the learning loop)
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

- [ ] 5. `st_mv` helper and NaN handling
  - [ ] 5.1 Add `compute_st_mv(lead_values: list) -> float | str` to `scripts/ecg_tools_plugin/tools.py`
    - Returns the minimum non-aVR value across the 12-lead array, or `"not measurable"` if all non-aVR values are NaN
    - Wire into `decide`: pass `st_mv` and the other five measurements as floats or `"not measurable"` to Jev
    - _Requirements: 1.5, 1.8, 1.9_

  - [ ]* 5.2 Write parametric tests for `st_mv` and NaN handling
    - **Property 3: `decide` payload — NaN handling** — cache entries with specific NaN patterns → Jev receives `"not measurable"` for those fields
    - **Validates: Requirements 1.5, 1.8**
    - **Property 4: `st_mv` computation** — 12-element arrays with known min excluding aVR → `st_mv` matches expected value or `"not measurable"`
    - **Validates: Requirements 1.9**
    - Add `tests/test_st_mv.py`: all valid leads, all NaN, one NaN, aVR excluded
    - _Requirements: 1.5, 1.8, 1.9_

- [ ] 6. Precompute cache script
  - [ ] 6.1 Create `scripts/precompute.py` (runs in project `.venv`)
    - Accepts `--fold` (non-empty set of `strat_fold` integers) and `--out` (output path) CLI arguments; raises `ValueError` if fold 10 is in the set without `--final`
    - Loads PTB-XL metadata and signals only for ECGs whose `strat_fold` is in the allowed set; raises `ValueError` before writing any cache entry for an out-of-fold ECG ID
    - Calls `ecg_guardian` for `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `rr_cv`; calls `compute_st_mv` for `st_mv`; calls ECGFounder placeholder and Jev for `ecgfounder_prob` and `decide_prob`
    - Writes one JSON cache file with no label columns (`scp_codes`, `af`, `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`, `extra_beats`, `pacemaker`, `strat_fold` excluded)
    - _Requirements: 7.1, 7.2, 7.5, 7.6, 7.7, 8.1, 8.2_

- [ ] 7. `run_hermes.py` evaluation runner
  - [ ] 7.1 Create `scripts/run_hermes.py` (Hermes venv)
    - Reads cache JSON; does not import `ecg_guardian`, `pandas`, or any project-specific module
    - For each `(ecg_id, finding)`: builds system prompt (SKILL.md content + measurements from cache with `"not measurable"` instruction), creates one `AIAgent` session per pair with `skip_memory=True` and all non-plugin toolsets disabled
    - Calls `run_conversation`; logs which tools were called; parses verdict and `hermes_prob` from response
    - On parse failure: retries once; if retry also fails records `verdict="failed"` and `hermes_prob=null`; continues to next ECG
    - Reads `ecgfounder_prob` and `decide_prob` from cache (never from Hermes's text); appends JSONL record; adds `escalated_label` only on `not_sure` rows
    - Prints failed-ECG count to stdout on completion
    - _Requirements: 2.3, 2.4, 2.5, 2.7, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 8.3_

  - [ ]* 7.2 Write JSONL output tests
    - **Property 5: JSONL record completeness** — write one `yes` record and one `not_sure` record → verify `escalated_label` present only on `not_sure`; `both_tools_called` present on all rows; `failed` verdict has `hermes_prob: null`
    - **Validates: Requirements 4.1, 4.3**
    - Add `tests/test_jsonl.py`
    - _Requirements: 4.1, 4.3, 4.5_

- [ ] 8. Learning loop
  - Create `scripts/learning_loop.py` (project `.venv`)
  - Builds balanced fold 8 batch per finding (10 present + 10 absent, configurable seed default 42, presented in random order without disclosing class balance to Hermes)
  - Draws or loads fixed fold 9 sample per finding (50 present, 100 absent, seed 42) to `results/hermes/fold9_sample_<finding>.json`; reuses saved sample on subsequent runs
  - Computes or loads baseline AUROC per finding from `results/hermes/baseline_<finding>.json` (includes `skill_md5`); updates baseline JSON on accepted proposal
  - Invokes `run_hermes.py` as a subprocess (never imports it); reveals labels; sends feedback prompt requesting one complete SKILL.md replacement per finding
  - Writes proposal to a uniquely named temp file; runs Hermes on fold 9 sample with proposed SKILL.md; accepts if AUROC delta > 0.02 and paired bootstrap 95% CI lower bound (1000 resamples) > 0; deletes temp file on rejection
  - At most 3 proposals per finding per run; writes summary JSON to `results/hermes/learning_loop_<finding>_<timestamp>.json`; exits with non-zero status if summary write fails
  - Placeholder guard: if ECGFounder returns constant 0.5 and `--dry-run` absent, print error and exit with non-zero status before evaluating any ECG
  - `--dry-run` redirects all output to `results/dry_run/`
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.6a, 5.6b, 5.7, 5.8, 5.9, 5.10, 5.11, 7.3, 7.4, 8.5_

- [ ] 9. Comparison script
  - Create `scripts/compare.py` (project `.venv`)
  - Reads JSONL verdict files for four arms: `ecgfounder_only` (scores on `ecgfounder_prob`), `jev_only` (scores on `decide_prob`), `hermes_before` (scores on `hermes_prob` using `.SKILL.md.orig`), `hermes_after` (scores on `hermes_prob` after learning)
  - Scores all four fold 9 arms exclusively on the fixed fold 9 sample (`fold9_sample_<finding>.json`)
  - Computes per-finding AUROC with 1000-resample bootstrap CI via `bootstrap_ci` from `run_feasibility.py`; includes `escalation_rate` and `mistakes_avoided` columns
  - Writes `results/hermes/comparison_fold9.csv` with columns: `arm`, `finding`, `auroc`, `auroc_lo`, `auroc_hi`, `n_pos`, `escalation_rate`, `mistakes_avoided`
  - `--final` draws or reuses fold 10 sample, evaluates all four arms, writes `results/hermes/comparison_fold10.csv`; without `--final`, exits with non-zero status if fold 10 is requested
  - Placeholder warning: prints warning before writing output if ECGFounder is a placeholder
  - Placeholder guard: exits without writing any output if ECGFounder is a placeholder and `--dry-run` absent
  - `--dry-run` redirects all output to `results/dry_run/`
  - _Requirements: 6.1, 6.2, 6.2a, 6.2b, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8_

- [ ] 10. Fold isolation tests and final checkpoint
  - [ ] 10.1 Add `tests/test_fold_isolation.py`
    - **Property 6: Fold isolation** — out-of-fold ECG IDs → `ValueError` raised before any data is returned; cache output contains no label columns
    - **Validates: Requirements 7.2**
    - _Requirements: 7.1, 7.2, 7.6, 7.7_

  - [ ] 10.2 Checkpoint — run full test suite
    - Run `pytest tests/` and confirm all tests pass
    - Fix any failures before closing this task

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests validate correctness properties from the design document
- The smoke test (Task 1) must pass before implementing the plugin skeleton (Task 2), as it establishes the AIAgent wire-up
- `run_hermes.py` and the plugin run in the Hermes Python 3.14 venv; all other scripts run in the project Python 3.15 venv — these two environments cannot share imports
- All ECGFounder calls use the `# PLACEHOLDER` implementation until the real model is available
- Fold 10 is sealed: no cache, no run, no output unless `--final` is explicitly passed

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "3", "4"] },
    { "id": 2, "tasks": ["2.2", "5.1"] },
    { "id": 3, "tasks": ["5.2", "6.1"] },
    { "id": 4, "tasks": ["7.1"] },
    { "id": 5, "tasks": ["7.2", "8"] },
    { "id": 6, "tasks": ["9"] },
    { "id": 7, "tasks": ["10.1", "10.2"] }
  ]
}
```
