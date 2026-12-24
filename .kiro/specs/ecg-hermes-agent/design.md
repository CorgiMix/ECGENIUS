# Design Document

## Overview

The ECG Hermes Agent adds an agentic decision layer on top of the existing ECG Guardian pipeline. A Hermes user plugin exposes two tools — `ecgfounder` (placeholder) and `decide` (Gemini Decision-backed) — to a Hermes `AIAgent` that evaluates one ECG/finding pair per session. A learning loop refines per-finding SKILL.md files using fold 8 data and validates improvements on a fixed fold 9 sample. A comparison script measures four arms against that fixed sample.

## Architecture

```
scripts/
  ecg_tools_plugin/   ← Hermes user plugin (Plugin object + two tools)
    __init__.py
    ecg_plugin_tools.py
    plugin.yaml
  precompute.py       ← runs in project .venv; writes label-free JSON cache
  install_plugin.py   ← copies ecg_tools_plugin/ to hermes-home/plugins/ecg_tools
  run_hermes.py       ← drives evaluation of ECGs across folds/findings
  learning_loop.py    ← proposes and validates SKILL.md updates
  compare.py          ← four-arm AUROC comparison

.hermes/skills/
  <finding>/SKILL.md  ← one reasoning guide for each of the 17 findings

results/
  hermes/             ← JSONL verdicts, fold samples, learning loop summaries
  dry_run/            ← same layout, used when --dry-run is active
```

**`scripts/precompute.py`** runs in the project `.venv`. Loads PTB-XL signals, calls `ecg_guardian` for measurements, computes `st_mv` itself (lowest ST level across the 11 leads without aVR), calls ECGFounder (placeholder) and Gemini Decision for probabilities. Writes one JSON cache file per allowed fold containing `ecg_id`, `finding`, all measurements listed in `ecg_guardian/agent_findings.py` (each a float or `"not measurable"`), `ecgfounder_prob`, and `decide_prob`. No label columns written.

**`scripts/install_plugin.py`** copies `scripts/ecg_tools_plugin/` to `C:\KIRO-project\hermes-home\plugins\ecg_tools` (`%HERMES_HOME%\plugins\ecg_tools`). No symlinks. Re-run after any edit to the plugin.

## Components and Interfaces

### `ecg_guardian/agent_findings.py`
The one list of the 17 findings (`af`, `pvc`, `pac`, `brady`, `tachy`, `sinus_arrhythmia`, `clbbb`, `crbbb`, `irbbb`, `avb1`, `lafb`, `imi`, `asmi`, `ami`, `lvh`, `isch`, `std`), their labels, their measurements and the questions for Gemini Decision. Labels are for sampling and scoring only.

### `scripts/ecg_tools_plugin/__init__.py`
Creates `plugin = Plugin()` from `hermes_sdk`; imports and re-exports the two tool functions decorated with `@plugin.tool()`.

### `scripts/ecg_tools_plugin/ecg_plugin_tools.py`
Houses the two tool functions. The plugin loads the cache JSON at import time (or on first tool call). It imports only the Python standard library, `hermes_sdk`, and `AIAgent` — never `ecg_guardian` or `pandas`.

### `scripts/run_hermes.py`
Iterates over ECG IDs and findings; for each pair, builds a system prompt, creates one `AIAgent` session, calls `agent.run_conversation(prompt)`, parses the response for verdict and probability, and appends a JSONL record. Also supports `--propose <finding>`: opens a single Hermes session to request one SKILL.md replacement for the given finding, then prints the proposed file content to stdout.

### `scripts/learning_loop.py`
Builds a balanced fold 8 batch, evaluates it via `run_hermes.py` logic, reveals labels, asks Hermes to propose a SKILL.md replacement, validates on the fixed fold 9 sample, and accepts or discards based on AUROC improvement criteria.

### `scripts/compare.py`
Reads JSONL verdict files for four arms and the fixed fold 9 sample, computes per-finding AUROC with bootstrap CI, and writes `comparison_fold9.csv`. Accepts `--final` to run fold 10.

### `.hermes/skills/<finding>/SKILL.md`
One file per finding. Contains: definition, measurements that indicate presence, measurements that indicate absence, and an explicit decision rule. Created with an immutable `.orig` copy.

### `st_mv` in `scripts/precompute.py`
`measure()` takes the ST level of each lead from `lead_measures` in `ecg_guardian/morphology.py` and keeps the lowest value without aVR, or `"not measurable"` if it cannot be computed. No change to `morphology.py` is needed.

## Data Models

**JSONL verdict record** (one line per ECG/finding):
```
ecg_id: int
finding: str              # one of the 17 names in agent_findings.py
verdict: str              # "yes" | "no" | "not_sure" | "failed"
hermes_prob: float|null   # parsed from Hermes's text response; null if verdict=="failed"
ecgfounder_prob: float    # read from cache (NOT from Hermes's text)
decide_prob: float        # read from cache (NOT from Hermes's text)
model: str
both_tools_called: bool   # true if both ecgfounder and decide were called this session
```

`escalated_label` is added by the project-venv scripts (`learning_loop.py`, `compare.py`) after joining with PTB-XL labels; it is never written by `run_hermes.py`.

**Learning loop summary JSON** (one file per finding per run):
```
finding, baseline_auroc, new_auroc, accepted,
n_ecgs_fold8, n_ecgs_fold9, elapsed_seconds, estimated_cost_usd
```

**Fold sample JSON**: list of ECG IDs saved to `results/hermes/fold9_sample_<finding>.json` on first draw; reused on subsequent runs.

**Baseline JSON**: `{"auroc": float, "skill_md5": str}`; updated on accepted proposal.

## Plugin Wiring

**Installation**: Run `scripts/install_plugin.py` to copy `scripts/ecg_tools_plugin/` to `C:\KIRO-project\hermes-home\plugins\ecg_tools` (`%HERMES_HOME%\plugins\ecg_tools`). No symlinks. Re-run after any edit to the plugin.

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
- Looks up pre-computed probabilities from the cache for the given `ecg_id`.
- Returns one probability for each of the 17 findings, read from cache. Loading a cache where an ECG has a missing finding is an error.
- Returns an error string to Hermes (does not raise) if `ecg_id` does not match the active session ECG.
- Raises `ValueError` naming the ID if `ecg_id` is not in the cache at all.
- No hardcoded fallback, no ECGFounder model call. All ECGFounder calls and the `# PLACEHOLDER` stub are in `precompute.py`.

### `decide(ecg_id: int, finding: str) -> float`
- Looks up `decide_prob` from the cache for the given `ecg_id` and `finding`.
- Returns the cached `decide_prob` float directly.
- Returns an error string to Hermes (does not raise) if `ecg_id` does not match the active session ECG.
- Raises `ValueError` naming the ID if `ecg_id` is not in the cache at all.
- No Gemini Decision call. All Gemini Decision calls are in `precompute.py`.

## Data Flow — One ECG/Finding Evaluation

1. **`precompute.py`** runs in the project `.venv`: loads PTB-XL signals, calls `ecg_guardian` for measurements, calls ECGFounder (placeholder) and Gemini Decision for probabilities, writes cache JSON — no labels.
2. **`run_hermes.py`** reads the cache (no `ecg_guardian` import). For each `(ecg_id, finding)`: build system prompt → instantiate `AIAgent` → call `run_conversation` → log which tools were called → parse verdict + `hermes_prob` → take `ecgfounder_prob`/`decide_prob` from cache → append JSONL record.
3. If response can't be parsed: retry once. If retry fails: record `verdict="failed"`, `hermes_prob=null`, continue.
4. After all ECGs: print failed-ECG count to stdout.
5. **`learning_loop.py`** and **`compare.py`** run in the project `.venv`; `run_hermes.py` is invoked as a subprocess.

## Learning Loop Flow

1. Use the fold 8 cache made by `precompute.py --fold 8`.
2. Per finding: draw 10 present + 10 absent ECGs from fold 8 (seed configurable, default 42); shuffle.
3. Run each ECG through the evaluation flow (steps 1–4 above); collect verdicts without disclosing class balance.
4. Draw or load the fixed fold 9 sample (`fold9_sample_<finding>.json`; 50 present, 100 absent, seed 42; fewer if the fold has fewer, as for `pac` and `ami`).
5. Compute or load the baseline AUROC from `results/hermes/baseline_<finding>.json` (computed on the fold 9 sample from step 4; also stores `skill_md5`).
6. Invoke `run_hermes.py --propose <finding>` as a subprocess, passing the feedback prompt (measurements, probs, verdicts, correct labels); capture stdout as the proposed SKILL.md text.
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
| `decision_only` | `decide_prob` |
| `hermes_before` | `hermes_prob` (run with `.hermes/skills/<finding>/SKILL.md.orig`) |
| `hermes_after` | `hermes_prob` (run after all accepted learning-loop updates) |

- AUROC computed with 1000 bootstrap resamples via `bootstrap_ci` from `run_feasibility.py`.
- Output columns: `arm`, `finding`, `auroc`, `auroc_lo`, `auroc_hi`, `n_pos`, `escalation_rate`, `mistakes_avoided`.
- Results written to `results/hermes/comparison_fold9.csv`; fold 10 requires `--final` and writes `comparison_fold10.csv`.
- If ECGFounder is a placeholder and `--dry-run` is absent, the script prints a warning and exits without writing output.

## Data Discipline

`scripts/precompute.py` keeps the folds separate:

- Each run handles exactly one fold (`--fold 8`, `9` or `10`) and writes one cache, `cache_fold<N>.json`.
- ECGs are drawn only from that fold. Labels are used only to choose the sample.
- If a saved sample contains an ECG from another fold, the script stops with an error before writing the cache.
- No label column is written to the cache: `scp_codes`, `af`, `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`, `extra_beats`, `pacemaker`, `strat_fold`.
- Fold 10 is refused unless `--final` is present.
- The learning batch uses only the fold 8 cache; validation uses only the fold 9 cache.

## Correctness Properties

### Property 1: `ecgfounder` cache lookup
For any ECG ID present in the fake cache, `ecgfounder` returns a dict with all 17 findings whose values match the cache entries exactly.
**Validates: Requirements 1.1, 1.2**

### Property 2: `decide` output range
Unit test with fake cache entry → result is float in [0.0, 1.0].
**Validates: Requirements 1.4**

### Property 3: `decide` session guard
Parametric pytest: `decide` called with an `ecg_id` different from the active session ECG → returns an error string without raising.
**Validates: Requirements 1.6, 1.7**

### Property 4: `st_mv` computation
Parametric pytest on `measure()` with fake ST values for 12 leads and a known min excluding aVR → `st_mv` matches expected value or `"not measurable"`.
**Validates: Requirements 1.9**

### Property 5: JSONL record completeness
Unit test: write one `yes` record and one `failed` record → verify `both_tools_called` present on all rows; `failed` row has `hermes_prob: null`; no row contains `escalated_label`.
**Validates: Requirements 4.1, 4.3**

### Property 6: Fold isolation
Pytest: a saved sample with an out-of-fold ECG ID → `precompute.py` stops with an error before writing the cache.
**Validates: Requirements 7.2**

## Error Handling

- **Missing ECG ID**: `ValueError` with the ID in the message, raised before any data is returned.
- **Out-of-fold ECG ID**: `precompute.py` stops with an error before writing the cache.
- **NaN measurements**: replaced with `"not measurable"` string in the Gemini Decision payload and system prompt; never causes a crash.
- **Invalid SKILL.md proposal**: treated as a rejected proposal; temp file deleted, production file unchanged.
- **Failed summary JSON write**: log error with target path and reason, exit with non-zero status.
- **Placeholder ECGFounder without `--dry-run`**: print error and exit with non-zero status before evaluating any ECG.
- **`--final` absent when fold 10 requested**: print error and exit with non-zero status.

## Testing Strategy

All tests use plain `pytest` (no Hypothesis). Tests are small and fast; no ECGFounder model, Gemini API key, or PTB-XL data required.

- `scripts/smoke_hermes.py` — smoke script run in the Hermes venv. Builds a fake in-memory cache with distinctive per-finding values (avb1: ecgfounder_prob=0.81, decide_prob=0.77; irbbb: ecgfounder_prob=0.13, decide_prob=0.19; std: ecgfounder_prob=0.24, decide_prob=0.28; the other 14 findings are the same as irbbb). Creates one `AIAgent` with `skip_memory=True`, plugin toolset enabled, all built-in toolsets disabled, and a stub SKILL.md system prompt. Calls `run_conversation`; inspects `result["messages"]` to log which tools were called and their return values; parses verdict and `hermes_prob`; prints PASS or FAIL.
- `tests/test_tools.py` — unit tests: `ecgfounder` returns the exact cache values for a known ECG ID; `decide` rejects a foreign `ecg_id`; `ecgfounder` rejects an `ecg_id` not in cache.
- `tests/test_st_mv.py` — parametric tests for `st_mv` computation: all valid leads, all NaN, one NaN, aVR excluded.
- `tests/test_jsonl.py` — test that `both_tools_called` is present on all rows; `failed` verdict has `hermes_prob: null`; no `escalated_label` in any row.
- `tests/test_fold_isolation.py` — test that `precompute.py` stops with an error for an out-of-fold ECG ID.
