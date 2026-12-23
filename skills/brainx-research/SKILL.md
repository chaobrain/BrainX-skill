---
name: brainx-research
description: Freeze research objectives, rules, execution evidence, and decisions for BrainX work. Use for formal research protocols, comparing frozen experimental evidence, and checking what supports a conclusion.
---

## Purpose and boundary

Freeze the authorized scope, data uses, comparisons, acceptance, required reviews, budget and stopping rules before running formal research. Keep ordinary edits and exploratory discussion in native tools. Carry cumulative cost and the prior protocol reference into an authorized revision.

## Read and append evidence

| API | Description |
|---|---|
| `read_tree(directory, refs)` | Resolve specific frozen records and ancestors for the supplied research identity. |
| `append_record(directory, record)` | Append one immutable record after checking its typed relations and exact protocol. |
| `budget_view(records, root, dimension, ...)` | Reconcile one dimension for the scoped Run history. Count shared execution once and report missing or conflicting measurements. |
| `decay_batch.py ... frontier` | Recompute assessments and read per-item results and decision branches for a bounded CPU comparison. |

Use an isolated directory or Git worktree for each contributor. Give one actual owner responsibility for integrating shared decisions. Keep raw outputs and execution identity. Query unknown jobs before deciding to retry. Retain the exact rules and source that produced each assessment.

Pass actual measurements by dimension on the Run, with its backend, execution scope, and real execution ID. Provide in-flight and reserve estimates separately. Set `history_complete` only after reconciling the applicable history with the backend. Missing measurements or conflicting values leave the remaining estimate unknown.

Open [the CPU demonstration](references/local-decay.md) to run a fixed BrainState method, inspect its evidence and reproduce the qualification check. Load the installed `brainx-evaluate` skill for comparison rules and `brainx-review` when policy requires independent assessment.

For the attested CPU reference workflow, open `brainx-review` → `references/attested-review.md` before authorizing or running the frozen RunSpec.

For a finite BrainState batch, see [the comparison and frontier fixture](references/finite-comparison.md).
