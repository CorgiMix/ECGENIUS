# Design Document

## Overview

The ECG Hermes Agent adds an agentic decision layer on top of the existing ECG Guardian pipeline. A Hermes user plugin exposes two tools — `ecgfounder` (placeholder) and `decide` (Jev-backed) — to a Hermes `AIAgent` that evaluates one ECG/finding pair per session. A learning loop refines per-finding SKILL.md files using fold 8 data and validates improvements on a fixed fold 9 sample. A comparison script measures four arms against that fixed sample.

## Architecture

```
scripts/
  ecg_tools_plugin/   ← Hermes user plugin (Plugin object + two tools)
    __init__.py
    tools.py
  precompute.py       ← runs in project .venv; writes label-free JSON cache
  install_plugin.py   ← copies ecg_tools_plugin/ to hermes-home/plugins/ecg_tools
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

**`scripts/precompute.py`** runs in the project `.venv`. Loads PTB-XL signals, calls `ecg_guardian` for measurements, calls ECGFounder (placeholder) and Jev for probabilities. Writes one JSON cache file per allowed fold containing `ecg_id`, `finding`, `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `st_mv`, `rr_cv` (each a float or `"not measurable"`), `ecgfounder_prob`, and `decide_prob`. No label columns written.

**`scripts/install_plugin.py`** copies `scripts/ecg_tools_plugin/` to `C:\KIRO-project\hermes-home\plugins\ecg_tools` (`%HERMES_HOME%\plugins\ecg_tools`). No symlinks. Re-run after any edit to the plugin.

## Components and Interfaces

### `scripts/ecg_tools_plugin/__init__.py`
Creates `plugin = Plugin()` from `hermes_sdk`; imports and re-exports the two tool functions decorated with `@plugin.tool()`.

### `scripts/ecg_tools_plugin/tools.py`
Houses the two tool functions. The plugin loads the cache JSON at import time (or on first tool call). It imports only the Python standard library, `hermes_sdk`, and `AIAgent` — never `ecg_guardian` or `pandas`.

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
finding: str              # "avb1" | "irbbb" | "std"
verdict: str              # "yes" | "no" | "not_sure" | "failed"
hermes_prob: float|null   # parsed from Hermes's text response; null if verdict=="failed"
ecgfounder_prob: float    # read from cache (NOT from Hermes's text)
decide_prob: float        # read from cache (NOT from Hermes's text)
model: str
both_tools_called: bool   # true if both ecgfounder and decide were called this session
escalated_label: int      # 0 or 1; present only when verdict == "not_sure"
```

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
- Raises `ValueError` naming the ID if `ecg_id` is not in the cache.
- Returns `{"avb1": float, "irbbb": float, "std": float}` with each value in `[0.0, 1.0]`.
- Rejects any `ecg_id` other than the one for the active session; returns an error string to Hermes rather than raising.
- When the real model is unavailable, the placeholder returns `{"avb1": 0.5, "irbbb": 0.5, "std": 0.5}` and is marked with a `# PLACEHOLDER` comment at its top.

### `decide(ecg_id: int, finding: str) -> float`
- Looks up all fields (`qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `st_mv`, `rr_cv`, `ecgfounder_prob`) from the cache for the given `ecg_id` and `finding`.
- Raises `ValueError` naming the ID if `ecg_id` is not in the cache.
- Rejects any `ecg_id` other than the one for the active session; returns an error string to Hermes rather than raising.
- For any of `qrs_ms`, `pr_ms`, `axis_deg`, `v1_late_r`, `rr_cv` that is stored as `"not measurable"`, passes that string to Jev unchanged.
- `st_mv` is computed by `precompute.py` as `min(st values excluding aVR)`; stored as `"not measurable"` if that minimum is NaN.
- Calls Jev with the measurements dict; returns Jev's probability as a float in `[0.0, 1.0]`.

## Data Flow — One ECG/Finding Evaluation

1. **`precompute.py`** runs in the project `.venv`: loads PTB-XL signals, calls `ecg_guardian` for measurements, calls ECGFounder (placeholder) and Jev for probabilities, writes cache JSON — no labels.
2. **`run_hermes.py`** reads the cache (no `ecg_guardian` import). For each `(ecg_id, finding)`: build system prompt → instantiate `AIAgent` → call `run_conversation` → log which tools were called → parse verdict + `hermes_prob` → take `ecgfounder_prob`/`decide_prob` from cache → append JSONL record.
3. If response can't be parsed: retry once. If retry fails: record `verdict="failed"`, `hermes_prob=null`, continue.
4. After all ECGs: print failed-ECG count to stdout.
5. **`learning_loop.py`** and **`compare.py`** run in the project `.venv`; `run_hermes.py` is invoked as a subprocess.

## Learning Loop Flow

1. Initialise `EcgTools` with allowed set `{8}`.
2. Per finding: draw 10 present + 10 absent ECGs from fold 8 (seed configurable, default 42); shuffle.
3. Run each ECG through the evaluation flow (steps 1–4 above); collect verdicts without disclosing class balance.
4. Draw or load the fixed fold 9 sample (`fold9_sample_<finding>.json`; 50 present, 100 absent, seed 42).
5. Compute or load the baseline AUROC from `results/hermes/baseline_<finding>.json` (computed on the fold 9 sample from step 4; also stores `skill_md5`).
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

### Property 1: `ecgfounder` placeholder output
Parametric pytest: several ECG IDs from the fake cache → returns dict with keys `{avb1, irbbb, std}`, all values 0.5.
**Validates: Requirements 1.3**

### Property 2: `decide` output range
Unit test with fake Jev mock returning 0.3 → result is float in [0.0, 1.0].
**Validates: Requirements 1.4**

### Property 3: `decide` payload — NaN handling
Parametric pytest: cache entries with specific NaN patterns → Jev receives `"not measurable"` for those fields.
**Validates: Requirements 1.5, 1.8**

### Property 4: `st_mv` computation
Parametric pytest: 12-element arrays with known min excluding aVR → `st_mv` matches expected value or `"not measurable"`.
**Validates: Requirements 1.9**

### Property 5: JSONL record completeness
Unit test: write one `yes` record and one `not_sure` record → verify field presence/absence.
**Validates: Requirements 4.1, 4.3**

### Property 6: Fold isolation
Parametric pytest: out-of-fold ECG IDs → `ValueError` before data returned.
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

All tests use plain `pytest` (no Hypothesis). Tests are small and fast; no ECGFounder model, Jev API key, or PTB-XL data required.

- `tests/test_plugin_smoke.py` — Task 1 smoke test: write a minimal fake cache JSON for one ECG and all three findings; install the plugin (or add `scripts/ecg_tools_plugin/` to `sys.path`); instantiate `AIAgent` with `skip_memory=True`, the plugin's toolset, all others disabled, and a simple system prompt; call `run_conversation` asking for a verdict; assert both tools were called and the response can be parsed.
- `tests/test_tools.py` — unit tests: placeholder `ecgfounder` returns `{"avb1":0.5,"irbbb":0.5,"std":0.5}`; `decide` rejects a foreign `ecg_id`; `ecgfounder` rejects an `ecg_id` not in cache.
- `tests/test_st_mv.py` — parametric tests for `st_mv` computation: all valid leads, all NaN, one NaN, aVR excluded.
- `tests/test_jsonl.py` — test that the JSONL writer emits `escalated_label` only on `not_sure` rows, omits it on `yes`/`no`, and emits `both_tools_called` correctly.
- `tests/test_fold_isolation.py` — test that `precompute.py`'s fold guard raises `ValueError` for an out-of-fold ECG ID.
