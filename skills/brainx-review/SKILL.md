---
name: brainx-review
description: Freeze, request, resume, and assess independent BrainX review for a specific design, run, comparison, or conclusion under the active evidence and access requirements.
---

## Freeze the review subject

Give the reviewer the exact subject, evidence and policy references and the permitted scope. For a pre-run review, supply the design and applicable existing evidence.

Record the actual reviewer identity, separation from the author, access restrictions and review receipt. Use the frozen policy to check independence. A different role name or session alone supplies no independent identity evidence.

## Request or resume a read-only review

Open [the native reviewer workflow](references/native-review.md) for a modeling evidence review in Claude Code or Codex. Use the exact frozen scope and evidence, start one logical review per subject, and retain the original report, thread, evidence digest and transport receipt. Resume a recorded review explicitly using its existing identity. Reuse stable IDs across retries and restarts.

Before asking for a new review, inspect the saved review and execution state. For historical projects, preserve earlier reports, approvals, run IDs, paths and any recorded review ID. A pending or uncertain submission needs reconciliation before new work is authorized.

| Outcome | Action |
|---|---|
| PASS | Retain the receipt for the exact reviewed versions and scope. |
| REFUSE | Send specific findings to the owner and request required review of the revised version. |
| BLOCKED | Record the missing capacity, identity, access or evidence and limit the conclusion. |

Keep the independent review verdict and its original evidence separate from the numerical assessment and backend receipt. Preserve historical `QUALIFIED` and `FIXTURE_VERIFIED` reports with their original bytes, inputs and method revision. New projects record these three evidence sources separately and have no deployment-signature intake or qualification issuance step.
