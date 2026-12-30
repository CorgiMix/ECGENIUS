---
name: af
description: How to decide whether a 12-lead ECG shows atrial fibrillation.
---

# Atrial fibrillation

## Definition
The atria fire chaotically: beats come at random times and there are no steady P waves.

## Evidence for
- `rr_cv` 0.12 or more, and `underlying_cv` still high after early beats are removed
- `p_cons` under 0.4 (no steady P wave)

## Evidence against
- `rr_cv` under 0.06 (regular rhythm)
- `p_cons` 0.6 or more
- irregular only because of early beats: `n_early` above 0 and low `underlying_cv`

## Decision rule
Yes needs BOTH an irregular underlying rhythm and `p_cons` under 0.4. Only one of them: not_sure.
