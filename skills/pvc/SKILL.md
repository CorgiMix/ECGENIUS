---
name: pvc
description: How to decide whether a 12-lead ECG shows ventricular extra beats (PVCs).
---

# Ventricular extra beats (PVCs)

## Definition
Early beats that start in the ventricles, so they look different from the normal beats.

## Evidence for
- `n_early` 1 or more with `early_sim` under 0.75

## Evidence against
- `n_early` 0
- `early_sim` 0.75 or more (same shape: more likely atrial)

## Decision rule
Yes when `n_early` is 1 or more and `early_sim` is under 0.75. If `early_sim` is 0.70 to 0.80: not_sure unless both tools agree.
