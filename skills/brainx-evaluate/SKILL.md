---
name: brainx-evaluate
description: Check BrainX experiments against frozen comparison rules, reference trajectories, expected units, and completeness. Use to record evaluation results and explain evidence limits.
---

## Evaluate the observed result

Resolve the frozen RunSpec and original output. Check units, sampling, coverage and applicability before interpreting the number. Retain the rule version, observed error and scope alongside the verdict.

| API | Description |
|---|---|
| `scripts/decay.py:simulate` | Integrate a finite linear voltage decay using BrainState and BrainUnit. |
| `scripts/decay.py:evaluate` | Compare all samples against the analytic solution at the frozen absolute tolerance. |

An incomplete or unit-incompatible trajectory is inconclusive. A valid failing trajectory can provide useful evidence. Record numerical checks, hypothesis interpretations and target acceptance as separate judgments. Load `brainx-research` for the local demonstration and provenance checks.
