---
name: avb1
description: How to decide whether a 12-lead ECG shows first-degree AV block.
---

# First-degree AV block

## Definition
The signal takes too long to pass from the atria to the ventricles, so the PR interval is long.

## Evidence for
- `pr_ms` over 200

## Evidence against
- `pr_ms` 190 or less
- no steady P waves (`p_cons` under 0.4): the PR interval is then not meaningful

## Decision rule
Yes when `pr_ms` is over 200 with steady P waves. From 190 to 210, or when `pr_ms` is not measurable: not_sure unless both tools agree.
