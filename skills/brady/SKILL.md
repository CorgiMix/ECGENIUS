---
name: brady
description: How to decide whether a 12-lead ECG shows sinus bradycardia.
---

# Sinus bradycardia

## Definition
A normal sinus rhythm that is slower than 60 beats per minute.

## Evidence for
- `hr_bpm` under 60
- `p_cons` 0.4 or more

## Evidence against
- `hr_bpm` 60 or more
- no steady P waves (`p_cons` under 0.4): slow, but not sinus

## Decision rule
Yes when `hr_bpm` is under 60 with steady P waves. From 58 to 62: not_sure unless both tools agree.
