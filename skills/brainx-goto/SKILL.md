---
name: brainx-goto
description: Choose the next bounded BrainX research activity from frozen objectives, valid evidence, unknowns, and remaining research resources. Use at the beginning of exploration or when a result changes the scientific decision.
---

## Select a bounded next activity

Use brainx-research to read the frozen objective, versions, relevant evidence, duplicate work, unresolved jobs, and remaining budget by resource dimension. Include reserves for confirmation and closeout. Use brainx-evaluate to check comparability, gaps, uncertainty, and any applicable frozen stopping rule.

- **Propose.** The native Coordinator records the selection, exact frozen research references, reason, applicable method, local limits, expected evidence, and what would change the decision. Open [Strategy methods and evidence](references/strategy-evidence.md) for the seven strategies and their limitations.
- **Probe.** The responsible Agent calls the owning Skill's existing method, project code, or applicable scientific library directly within those limits. Use brainx-evaluate on actual method output under the frozen rules. Preserve technical failures, missing observations, incompatible inputs, and uncertainty.
- **Update.** Append actual feedback linked to the original choice and expectation, real Run and Assessment references, observed outcomes and costs, and remaining uncertainty. The Coordinator records any continue, switch, or stop decision and its reason. Keep pending execution separate from planning or scientific decisions. Query an unresolved Run before considering a repeat.

Keep the global direction with the Coordinator. A bounded method may execute its local plan and return objective checks or unknowns. Route known local technical repairs to the responsible Agent and obtain authorization for material scope or budget changes.

For a finite CPU comparison with partial coverage and explicit decision revisions, open `brainx-research` → `references/finite-comparison.md`.
