---
name: lafb
description: How to decide whether a 12-lead ECG shows left anterior fascicular block.
---

# Left anterior fascicular block

## Definition
One branch of the left conduction system is blocked, so the heart axis turns far to the left.

## Evidence for
- `axis_deg` below -45

## Evidence against
- `axis_deg` above -30
- left bundle branch block (wide QRS with negative `v1_net`)

## Decision rule
Yes when `axis_deg` is below -45 without left bundle branch block. From -45 to -30: not_sure unless both tools agree.
