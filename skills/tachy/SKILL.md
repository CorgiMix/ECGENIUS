---
name: tachy
description: How to decide whether a 12-lead ECG shows sinus tachycardia.
---

# Sinus tachycardia

## Definition
A normal sinus rhythm that is faster than 100 beats per minute.

## Evidence for
- `hr_bpm` over 100
- regular: `rr_cv` under 0.06

## Evidence against
- `hr_bpm` 100 or less
- `rr_cv` 0.12 or more (fast and irregular suggests atrial fibrillation)

## Decision rule
Yes when `hr_bpm` is over 100 and the rhythm is regular. P waves are hard to measure at fast rates, so low `p_cons` alone does not rule it out. From 98 to 102: not_sure unless both tools agree.
