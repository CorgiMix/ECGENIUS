---
name: sinus_arrhythmia
description: How to decide whether a 12-lead ECG shows sinus arrhythmia.
---

# Sinus arrhythmia

## Definition
A sinus rhythm whose rate drifts smoothly, usually with breathing.

## Evidence for
- `rr_cv` 0.06 or more
- `p_cons` 0.4 or more
- `n_early` 0

## Evidence against
- `rr_cv` under 0.06
- variation explained by early beats (`n_early` above 0, low `underlying_cv`)
- `p_cons` under 0.4 (more likely atrial fibrillation)

## Decision rule
Yes when the rhythm varies, P waves are steady and early beats do not explain it.
