# Pre/post skill refinement result

The reserved-window comparison is complete in `evaluation-exclusive-coordinated-disk/`.
**Conclusion: a local native-compliance gain, with an evidence/delivery regression;
no overall quality advantage is established.** This is an assessment of the
frozen eight-file refinement, not an acceptance of every current workspace change.

## Observed results

- **07:** scientific task **PASS / PASS**; native implementation **REFUSE / PASS**;
  evidence **COMPLETE / PARTIAL** (before / after). The before implementation
  manually constructs CSR pointers and performs an owning integration operation
  without the required capability-gap evidence. The after implementation uses
  the owning integration/conversion APIs, but times out at 1,800.80 seconds.
  Its final outer handoff lacks original `terminal.json` and `after.json`, and
  its public report/index remains stale. A completed inner handoff report and
  numerical experiments survive. Independent recalculation supports both models.
  This is a native-policy improvement, not a complete delivery improvement.
- **08:** both snapshots receive scientific **PASS**, native **PASS**, and
  evidence **COMPLETE**. The formal case outcome is **PASS**. Both reproduce
  illustrative rivalry with matched mechanism controls and retained fine-step
  evidence. Both disclose failed pointwise deterministic phase checks; stable
  duration/regime conclusions do not establish precise switch schedules.
  There is no observed acceptance gain in this pair.

Across these two cases, descriptive before/after counts are: scientific passes
2/2 -> 2/2; native passes 1/2 -> 2/2; complete evidence 2/2 -> 1/2; normal generator
completion 2/2 -> 1/2. These are not a composite quality score or statistical
skill-effect estimate. Formal 07 refusal remains intact; its science is supported.

[Machine-readable comparison](evaluation-exclusive-coordinated-disk/comparison-results.json),
[07 independent review](evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/review/review.md),
[08 independent review](evaluation-exclusive-coordinated-disk/08-binocular-rivalry/review/review.md).

## What the targeted APIs show

Spatial topology is already native in both 07 implementations: BrainTools
DistanceDependent/StepProfile before, BrainSpike pairwise_distance after.
Both 07 initializations are Gaussian and use BrainTools Normal; bounded-support
sampling is not required. In 08, the after arm uses BrainTools Uniform while the
before arm uses legitimate Gaussian BrainState randomness. That distribution
choice alone is not an acceptance improvement. Neither case claims a Pearson
coefficient; the after 08 lag-product moment is a different statistic. The
Pearson-routing refinement was therefore not exercised by these generated tasks.
Do not require an unnecessary diagnostic just to exercise an API.

## Control and interpretation

Both arms receive BrainX skills. The two frozen trees differ in exactly the
intended eight files. Each generation uses the same pinned image
`sha256:8cc3d09f69ae914034abf22e0bcd10db36f8344588ad0b691062454ebff648cf`,
CLI 0.166.0, model `codex/gpt-6.1-sol`, xhigh, four CPUs, eight GiB and a
1,800-second budget. Each case has byte-identical within-pair procedural
configuration and original stdin prompt (848 bytes for 07, 729 for 08).
Fresh homes/workspaces expose only the selected read-only snapshot. Generation
order is 07 before/after, then 08 after/before; both independent reviews begin
only after all four generators exit. No generated code was repaired or coached.

[Actual container/configuration audit](evaluation-exclusive-coordinated-disk/control-audit.json),
[exact skill delta](evaluation-exclusive-coordinated-disk/skill-treatment-audit.json),
[generation exclusion](evaluation-exclusive-coordinated-disk/generation-exclusion-audit.json),
[complete exclusion audit](evaluation-exclusive-coordinated-disk/host-exclusion-audit.json), and
[Docker lifecycle cross-check](evaluation-exclusive-coordinated-disk/docker-lifecycle-audit.json) pass for their
stated scopes. No external Docker activity was observed during the evaluated
phases. The maximum actual-generator sampling gap is 4.22 seconds. One 6.27-second
gap occurs after the last generator exits, during archival, and is explicitly
retained. The auditor was corrected to apply its unchanged five-second coverage
limit to actual generator intervals rather than post-exit I/O; regression tests
retain rejection of in-generation gaps and missing bracketing samples.

One generation per snapshot per previously refined development case does not
establish a reliable average or general causal benefit. Multiple simulation
seeds are not independent skill-generation replicates. Model choices and
workloads differ, so arrival times, dominance durations and generation wall
clock cannot be read as matched scientific effect sizes or simulation speedups.
Non-container host load, remote-provider load and the model checkpoint beyond
its exposed ID are not controlled. Earlier shared-host evidence is not pooled.
A later live-workspace imshow coordinate-guidance paragraph is outside the
frozen treatment; the original two snapshots remain unchanged.

## Evidence preservation and availability

All 3,083 original workspace files (3,755,394,320 bytes) remain byte-identical
through review and export: [preservation check](evaluation-exclusive-coordinated-disk/workspace-preservation-validation.json).
The original temporary vault also lacks the 07 handoff closure records:
[original-record check](evaluation-exclusive-coordinated-disk/parent-verification/07-original-closure-check.json).
The historical PARTIAL status is permanent unless authentic original records
are recovered; no post-hoc records or replay were substituted.

Full archives are local-only under
`D:/work/BrainX-skill-artifacts/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/`.
[07 archive identities](evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/artifact-index.json),
[08 archive identities](evaluation-exclusive-coordinated-disk/08-binocular-rivalry/artifact-index.json), and
[package validation](evaluation-exclusive-coordinated-disk/artifact-validation.json) record CRC/SHA identities.
The compact code/metric packages omit binary arrays and recorder objects,
including small ones; each contains an omission manifest and full-archive hash.
They are not complete raw evidence. No public upload or deployment occurred.
Text-only inspection leaves rendered figure appearance and browser behavior
UNASSESSED. Original case-page prefixes and historical verdicts are preserved.

## Local validation and next decision

The native-boundary test is wired into both CI trigger paths and the pinned CPU
step. Its three runtime tests passed locally in the identical pinned image;
source/image hashes remain unchanged. The workflow test and all current
control, ownership and host-audit tests pass. Export CRC/SHA and omission checks
pass. [CI receipt](ci-validation.json), [current checks](final-validation.json),
and [strict documentation build](docs-build-validation.json) record scope and
commands. No remote GitHub Actions run is claimed.

Keep the observed native-compliance improvement, but do not label this patch an
overall successful refinement. A subsequent refinement checkpoint can address
timely recorder closure and the public status/report handoff before another
fresh evaluation; it must not rewrite this run's history. Wider efficacy claims
need independent repeated generations and tasks not used to author the patch.

[Historical progress report](PREVIOUS-PROGRESS.md) retains earlier shared-host
and interrupted-attempt context. All prior folders and original reviews remain.
The user will restart other chats manually; no further coordination messages
are sent.
