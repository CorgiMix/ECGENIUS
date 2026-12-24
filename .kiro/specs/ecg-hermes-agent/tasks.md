# Implementation Plan: ECG Hermes Agent

## Overview

Implement the agentic decision layer on top of the existing ECG Guardian pipeline. A Hermes plugin exposes two tools to an AIAgent that evaluates one ECG/finding pair per session. A learning loop refines per-finding SKILL.md files and a comparison script measures four arms. The tasks follow a bottom-up order: plugin skeleton + installer + smoke script first, then skill files, the `st_mv` test, the precompute cache, the evaluation runner, the learning loop, the comparison script, and finally fold-isolation tests.

## Tasks

- [x] 1. Plugin skeleton, installer, and smoke script
  - [x] 1.1 Create `scripts/ecg_tools_plugin/__init__.py`: instantiate `plugin = Plugin()` from `hermes_sdk`; import and re-export the two tool functions decorated with `@plugin.tool()`
  - [x] 1.2 Create `scripts/ecg_tools_plugin/ecg_plugin_tools.py`
    - Load cache JSON at import time (path from env var or config)
    - `ecgfounder(ecg_id: int) -> dict`: returns one probability for each of the 17 findings by reading pre-computed probabilities from the cache for the given `ecg_id`; returns an error string (does not raise) if `ecg_id` does not match the active session ECG; raises `ValueError` naming the ID if `ecg_id` is not in the cache
    - `decide(ecg_id: int, finding: str) -> float`: returns the pre-computed `decide_prob` from the cache for that ECG and finding; same session-mismatch and missing-ID behaviour as `ecgfounder`
    - No calls to Gemini Decision, no hardcoded probabilities; no imports of `ecg_guardian` or `pandas`
    - _Requirements: 1.1, 1.2, 1.4, 1.6, 1.7, 2.10_
  - [x] 1.3 Create `scripts/install_plugin.py`: use `shutil.copytree` to copy `scripts/ecg_tools_plugin/` to `%HERMES_HOME%/plugins/ecg_tools`; remove destination first if it exists so the copy is idempotent; no symlinks; print source and destination paths
    - _Requirements: 2.1, 2.8_
  - [x] 1.4 Create `scripts/smoke_hermes.py` (run in Hermes venv)
    - Builds a fake in-memory cache with distinctive values per finding for `ecg_id=1`: avb1 `ecgfounder_prob=0.81` / `decide_prob=0.77`; irbbb `ecgfounder_prob=0.13` / `decide_prob=0.19`; std `ecgfounder_prob=0.24` / `decide_prob=0.28`; the other 14 findings are the same as irbbb
    - Sets active session ECG to `ecg_id=1`; creates one `AIAgent` with `skip_memory=True`, `enabled_toolsets=["ecg_tools"]`, all built-in toolsets disabled (`terminal`, `file`, `web`, `browser`, `computer_use`, `memory`), and a stub SKILL.md system prompt
    - Calls `run_conversation`; inspects `result["messages"]` to log which tools were called and the values they returned; parses verdict and `hermes_prob`
    - Prints tools called, returned values, verdict, `hermes_prob`, then prints `PASS` if both tools were called and the response is parseable, else `FAIL`
    - _Requirements: 1.1, 1.2, 1.4, 2.1, 2.5_

- [ ] 2. SKILL.md files
  - Create `.hermes/skills/<finding>/SKILL.md` for each of the 17 findings
  - Each file contains four named sections: plain-language definition of the finding; measurements indicating presence (with threshold values); measurements indicating absence (with threshold values); numeric threshold or explicit decision rule
  - Measurement names must match `ecg_guardian` output exactly (the names in `ecg_guardian/agent_findings.py`)
  - No PTB-XL fold numbers, patient identifiers, or label values in any file
  - Copy each file to `SKILL.md.orig` in the same directory (immutable originals, never overwritten by the learning loop)
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

- [ ] 3. Test for `st_mv`
  - The calculation is already written, in `measure()` in `scripts/precompute.py`: lowest ST level without aVR, or `"not measurable"`
  - Still to do: add `tests/test_st_mv.py` with parametric pytest cases: all valid leads, all NaN, one NaN, aVR index correctly excluded
  - _Requirements: 1.9_

- [ ] 4. Precompute cache script (written; 17 findings; `--check` passed with the old 3 findings; still to do: `--check` again, then `--fold 8 --dry-run`)
  - `scripts/precompute.py` (project `.venv`)
  - Options: `--check` (one real ECG), `--fold 8`, `9` or `10` (one fold per run), `--dry-run`, `--pos`, `--neg`, `--seed`; fold 10 is refused without `--final`
  - Output: `results/hermes/cache_fold<N>.json`, or `results/dry_run/` with `--dry-run`
  - Uses labels only to choose the sample; stops with an error before writing the cache if a saved sample has an out-of-fold ECG ID
  - Calls `ecg_guardian` for all measurements listed in `ecg_guardian/agent_findings.py`; reads `ecgfounder_prob` from `data/ecgfounder_probs.csv`, or uses 0.5 (marked `# PLACEHOLDER`) with `--dry-run`; calls Gemini Decision for `decide_prob`
  - Writes one JSON cache file containing no label columns (`scp_codes`, `af`, `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`, `extra_beats`, `pacemaker`, `strat_fold` excluded)
  - _Requirements: 7.1, 7.2, 7.5, 7.6, 7.7, 8.1, 8.2_

- [ ] 5. `run_hermes.py` evaluation runner
  - Create `scripts/run_hermes.py` (Hermes venv)
  - Reads cache JSON; no imports of `ecg_guardian`, `pandas`, or any project-specific module
  - For each `(ecg_id, finding)`: builds system prompt (SKILL.md content + measurements from cache; states that `"not measurable"` values are uninformative); creates one `AIAgent` session per pair with `skip_memory=True` and all non-plugin toolsets disabled; calls `run_conversation`; inspects `result["messages"]` to set `both_tools_called`; parses verdict and `hermes_prob`
  - On parse failure: retries once; if retry also fails records `verdict="failed"` and `hermes_prob=null`; continues to next ECG
  - Reads `ecgfounder_prob` and `decide_prob` from cache (never from Hermes's text); writes JSONL record with no `escalated_label` field in any row
  - Prints failed-ECG count to stdout on completion
  - Also supports `--propose <finding>`: opens a conversation to request one complete SKILL.md replacement for the given finding; prints the proposed file content to stdout
  - Add `tests/test_jsonl.py`: verify `both_tools_called` present on all rows; `failed` verdict has `hermes_prob: null`; no `escalated_label` in any row
  - _Requirements: 2.3, 2.4, 2.5, 2.7, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 8.3_

- [ ] 6. Learning loop
  - Create `scripts/learning_loop.py` (project `.venv`)
  - Builds balanced fold 8 batch per finding (10 present + 10 absent, configurable seed default 42, presented in random order without disclosing class balance to Hermes)
  - Draws or loads fixed fold 9 sample per finding (50 present, 100 absent, or all there are; seed 42) to `results/hermes/fold9_sample_<finding>.json`; reuses saved sample on subsequent runs
  - Computes or loads baseline AUROC per finding from `results/hermes/baseline_<finding>.json` (includes `skill_md5`); updates baseline JSON on accepted proposal
  - Invokes `run_hermes.py` as a subprocess for evaluation and for `--propose <finding>` to request SKILL.md proposals; never imports `run_hermes.py`
  - Reveals labels; writes each proposal to a uniquely named temp file; runs Hermes on fold 9 sample with proposed SKILL.md; accepts if AUROC delta > 0.02 and paired bootstrap 95% CI lower bound (1000 resamples) > 0; deletes temp file on rejection
  - Adds `escalated_label` to JSONL rows in the project venv by joining with PTB-XL labels after each subprocess completes
  - At most 3 proposals per finding per run; writes summary JSON to `results/hermes/learning_loop_<finding>_<timestamp>.json`; exits with non-zero status if summary write fails
  - Placeholder guard: if ECGFounder returns constant 0.5 and `--dry-run` absent, print error and exit with non-zero status before evaluating any ECG
  - `--dry-run` redirects all output to `results/dry_run/`
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.6a, 5.6b, 5.7, 5.8, 5.9, 5.10, 5.11, 7.3, 7.4, 8.5_

- [ ] 7. Comparison script
  - Create `scripts/compare.py` (project `.venv`)
  - Reads JSONL verdict files for four arms: `ecgfounder_only` (scores on `ecgfounder_prob`), `decision_only` (scores on `decide_prob`), `hermes_before` (scores on `hermes_prob` using `.hermes/skills/<finding>/SKILL.md.orig`), `hermes_after` (scores on `hermes_prob` after all accepted learning-loop updates)
  - Adds `escalated_label` via label join in the project venv; scores all four fold 9 arms exclusively on the fixed fold 9 sample (`fold9_sample_<finding>.json`)
  - Computes per-finding AUROC with 1000-resample bootstrap CI via `bootstrap_ci` from `scripts/run_feasibility.py`; outputs columns: `arm`, `finding`, `auroc`, `auroc_lo`, `auroc_hi`, `n_pos`, `escalation_rate`, `mistakes_avoided`
  - Writes `results/hermes/comparison_fold9.csv`
  - `--final`: draws or reuses fold 10 sample (same sizes and seed as fold 9), evaluates all four arms, writes `results/hermes/comparison_fold10.csv`; exits with non-zero status if fold 10 requested without `--final`
  - Placeholder warning: prints warning before writing output if ECGFounder is a placeholder; exits without writing output if ECGFounder is a placeholder and `--dry-run` absent
  - `--dry-run` redirects all output to `results/dry_run/`
  - _Requirements: 6.1, 6.2, 6.2a, 6.2b, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8_

- [ ] 8. Fold isolation tests and final checkpoint
  - [ ] 8.1 Add `tests/test_fold_isolation.py`: verify that `precompute.py` stops with an error for out-of-fold ECG IDs; verify cache output contains no label columns
    - _Requirements: 7.1, 7.2, 7.6, 7.7_
  - [ ] 8.2 Checkpoint — run full test suite
    - Run `pytest tests/` and confirm all tests pass; fix any failures before closing this task

## Notes

- Each task references specific requirements for traceability
- `run_hermes.py` and the plugin run in the Hermes Python 3.14 venv; all other scripts run in the project Python 3.15 venv — these two environments cannot share imports
- All ECGFounder calls use the `# PLACEHOLDER` implementation in `precompute.py` until the real model is available; the plugin reads pre-computed values from the cache and never calls ECGFounder or Gemini Decision
- `escalated_label` is never written by `run_hermes.py`; it is added in the project venv by `learning_loop.py` and `compare.py` via a label join after subprocess completion
- Fold 10 is sealed: no cache, no run, no output unless `--final` is explicitly passed

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "1.4"] },
    { "id": 1, "tasks": ["2", "3"] },
    { "id": 2, "tasks": ["4"] },
    { "id": 3, "tasks": ["5"] },
    { "id": 4, "tasks": ["6", "7"] },
    { "id": 5, "tasks": ["8.1", "8.2"] }
  ]
}
```
