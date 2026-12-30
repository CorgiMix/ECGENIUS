---
name: pac
description: How to decide whether a 12-lead ECG shows atrial extra beats (PACs).
---

# Atrial extra beats (PACs)

## Definition
Early beats that start in the atria, so they look like the normal beats.

## Evidence for
- `n_early` 1 or more with `early_sim` 0.75 or more
- otherwise regular rhythm: low `underlying_cv`, `p_cons` 0.4 or more

## Evidence against
- `n_early` 0
- `early_sim` under 0.75
- irregular throughout with no steady P waves (more likely atrial fibrillation)

## Decision rule
Yes when early beats have the normal shape and the rest of the rhythm is regular. If the whole rhythm is irregular: no, or not_sure.
