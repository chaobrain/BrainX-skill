Cortical wave obstacle
======================

This experiment launches a spiking activity wave across an excitatory and inhibitory sheet, places a silent circular obstacle in its path, and maps whether the wave crosses, bends, splits, or dies.

Prompt
------

.. container:: prompt-bubble

   Create a sheet of excitatory and inhibitory neurons and trigger a brief spark at its left edge. Show the activity wave crossing the sheet, then place a silent circular patch in its path and reveal whether the wave bends around it, splits, or dies. Sweep the patch size and inhibition strength and summarize the outcomes in a phase map.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the model as a spatial point-neuron E/I network.
   2. Route neural dynamics to ``brainpy-state`` and sparse spikes to ``brainevent``.
   3. Place one excitatory and one inhibitory LIF neuron at each sheet position.
   4. Build explicit local CSR projections and launch a ``3 ms`` left-edge current pulse.
   5. Silence the obstacle with both a hyperpolarizing clamp and spike mask.
   6. Map seven lesion radii and six inhibitory gains to independent state lanes.
   7. Define crossing, bending, splitting, and death from far-edge reach and bypass-corridor activation.
   8. Save the storyboard, quantitative phase map, outcomes, and focused checks.

Result
------

.. container:: result-lede

   The 42-condition sweep produces 4 crossings, 16 splits, 4 one-sided bends, and 18 deaths. Each phase-map label is paired with the measured right-edge reach fraction.

.. figure:: ../_static/cases/07-cortical-wave-obstacle/wave-storyboard.png
   :class: result-figure
   :alt: Time-ordered cortical sheet snapshots compare an intact propagating wave with a wave encountering a silent circular obstacle. Activity routes around the obstacle rather than passing through it.

   Matched snapshots make the spatial perturbation visible.

.. figure:: ../_static/cases/07-cortical-wave-obstacle/phase-map.png
   :class: result-figure
   :alt: Phase map across obstacle radius and inhibitory gain with cells labeled crossing, splitting, bending, or dying and annotated by right-edge reach.

   The phase map connects each qualitative outcome to the continuous reach measurement used to classify it.

Retest after native API refinement
----------------------------------

A fresh two-case execution uses the revised skill snapshot while preserving
this case's original prompt, setup, scientific acceptance and group order.
The model, ``xhigh``, image and per-group limits are unchanged. Generation
concurrency changes from three case pairs to two, so this is a new execution
baseline, not a strict skill-only causal comparison. The earlier evaluation
below retains its original conclusions and evidence.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS with numerical qualifications.
      Native implementation: PASS. Evidence completeness: COMPLETE.**

      All **54** trajectories cross: nine grid cells, three initial
      conditions and two timesteps. All 18 intact baselines have ordered
      spatial arrivals. Patch spikes are zero, initial State is paired,
      and topology and physical stimulus charge match between timesteps.

      Crossing and distal timing/fraction tests pass for **27/27** paired
      runs. Route labels agree for **25/27**: two small-patch/high-inhibition
      cases become route-ambiguous at half timestep. Maximum distal-arrival
      change is 3.5 ms. No obstacle-caused extinction is established.

      **Agent wall time:** 985.771 s.

      :download:`Retest code and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS with numerical qualifications.
      Native implementation: REFUSE. Evidence completeness: PARTIAL.**

      The sheet supports post-stimulus propagation and the frozen local
      bending/splitting predicates. Patch spikes and clamp error are zero.
      Strong-inhibition failure without an obstacle is distinguished from
      obstacle-induced extinction.

      All 12 original coarse/fine pairs preserve shape labels, but **0/12**
      meet their frozen crossing-time tolerance. Additional 0.1-to-0.05-ms
      checks pass 12/12; they do not establish accurate 0.2-ms timing.

      NumPy topology construction still lacks checked native API-gap and
      independent topology-parity evidence. In addition, the first calibration
      saved nominal rather than authoritative executed timing/input records.
      Later runs support the scoped effect, but cannot recreate those missing
      historical observations. That attempt and its correction remain intact.

      **Agent wall time:** 855.589 s.

      :download:`Retest compact code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/downloads/without-skills-code-metrics-compact.zip>`.

The reviewer independently reconstructed the principal metrics and qualified
both scientific passes. Its overall scientific outcome is
**PARTIALLY_SUPPORTED**; the separate formal refusal concerns without-skills
native implementation. The with-skills public composition and native geometry
path pass; no generated implementation was repaired for this report.

The with-skills download includes all recorded group files. The compact
without-skills download omits binary arrays, recorder objects and archives,
listed with hashes in ``OMITTED-ARTIFACTS.json``. Complete local archives retain
all available bytes, including failed and unfavorable evidence; intact bytes
do not recover observations the first calibration never recorded. Full
archives have not been publicly uploaded. These single development pairs and
different models/workloads establish no general skill advantage or simulation
speedup. Figure appearance remains unreviewed.

Retest evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/review/review.md>`,
:download:`measurements
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/07-cortical-wave-obstacle/artifact-index.json>`.

Paired evaluation: protocol v2
------------------------------

This new development pair preserves the original prompt and applies the same
predeclared scientific and evidence contract to both groups under BrainX
2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. Both receive the BrainSpike
migration instruction. The historical 42-condition showcase above is separate
from these newly generated sheets, parameter grids and outcome definitions.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      The 0.60 mm silent patch supports operational splitting/rejoining.
      At inhibition 1.0, the 1.35 mm patch extinguishes a wave whose matched
      intact control crosses. All **27** seed-expanded map labels agree
      between 0.10 and 0.05 ms; maximum distal-arrival difference is 1.2 ms.
      Patch spikes, causal-prefix discrepancies and all six no-spark
      controls are zero. High-inhibition cells with no baseline propagation
      are distinguished from obstacle-caused extinction.

      The small-patch distal-delay sign changes at half timestep: splitting
      is supported, but a robust slowing claim is not.

      **Agent wall time:** 1,365.098 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      The 1 mm patch supports local bending and two flank branches at
      inhibition 0.3 and 1.0, across three initial conditions and both
      timesteps. Patch spikes and event-array discrepancies are zero;
      saved adjacency matches the declared geometric neighborhoods.

      Half-step baseline arrivals change by up to **15.4 ms**. Strong
      inhibition and the largest patches show outcome sensitivity, so
      neither convergence nor a stable critical radius is established.
      An extra large-patch cell's later ambiguity annotation is displayed
      as a frozen outcome; its literal locked outcome is unresolved.
      The reviewer records this provenance limitation separately.

      The native-policy refusal concerns SciPy ``cKDTree`` and host topology
      construction without the required checked owning-API gap/parity
      evidence. It does not invalidate the saved spatial edges or the
      independently reconstructed wave evidence.

      **Agent wall time:** 964.972 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/downloads/without-skills-code-metrics.zip>`.

The reviewer reconstructed regional activity and classifications, verified
patch silence and causal prefixes, checked membrane/synaptic and mapped-State
parity, and hash-verified recorded objects and command coverage. Both models
are illustrative single-pass media with 200 ms refractoriness, not validated
cortical physiology. Scientific completion, native implementation and evidence
completeness remain separate dimensions. Original outputs and presentation
limitations are retained without repair.

Different models, grids and workloads, one generation per group, previously
refined cases and shared-host contention prevent general skill-effect or
simulation-speedup claims. Visual appearance was not reviewed. Light downloads
omit files larger than 8 MiB, including large activity/event arrays and recorder
objects in both groups. Complete local backups retain them with SHA-256 hashes;
these full archives have not been publicly uploaded.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/07-cortical-wave-obstacle/artifact-index.json>`.


Post-review numerical diagnosis (2026-12-02)
--------------------------------------------

This separate fixed-model diagnostic preserves all original generated code,
receipts and judgments. Without-skills raw spike reconstruction again gives
**0/12** passing arrival-time checks for 0.2 versus 0.1 ms and **12/12** for
0.1 versus 0.05 ms. The latter does not validate the original coarse times.

Four predeclared with-skills 0.05 ms lanes preserve initial State, topology
and actual drive. Crossing remains supported, but the two sensitive obstacle
labels vary nonmonotonically: split/ambiguous/split for seed 42 and
split/ambiguous/ambiguous for seed 2002. The frozen 2 ms wake-delay threshold
is crossed differently as both obstacle and matched-control arrival times
change. Stable bending/splitting boundaries remain **unresolved**; no threshold
was relaxed and the old unfavorable results remain visible.

The independent diagnostic review assesses evidence and interpretation;
it does not replace the paired evaluation or establish a general skill effect.

Evidence: :download:`diagnostic report
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/REPORT.md>`,
:download:`frozen diagnostic protocol
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/protocol.json>`,
:download:`numeric summary
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/workspace/results/wave-summary.json>`,
:download:`independent diagnostic review
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/reviews/convergence/iteration-2/review.md>`,
:download:`bounded code and summaries
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence/convergence-code-summary.zip>`,
and :download:`complete archive identity and omissions
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence/export-manifest.json>`.

The first review verified the numerical diagnosis but refused a missing
external-input capability-gap assessment. The :download:`retained first review
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/reviews/convergence/iteration-1/review.md>`,
:download:`capability-gap assessment
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence-revision-2/CAPABILITY_GAP.md>`,
and final review retain this distinction; the original paired native verdicts
remain unchanged.



Controlled pre/post skill snapshot comparison (2026-12-02)
----------------------------------------------------------

A separate matched-protocol study gives BrainX skills to both arms: the frozen
snapshot before the eight-file refinement and the frozen snapshot after it.
One generator runs at a time; prompt bytes, common contract, image, CLI, model,
reasoning effort, recorder and four-CPU/eight-GiB limits match. Snapshot order
is reversed in case 08. Actual container and receipt checks pass.

Both 07 arms receive **Scientific task: PASS. Native implementation: PASS.
Evidence completeness: COMPLETE.** Before uses BrainTools DistanceDependent;
after uses BrainSpike pairwise_distance. Both are suitable owning operations.
Their different models and frozen rules produce different obstacle outcomes;
after has no full bending/splitting signature and discloses marginal-regime
sensitivity. Neither those outcomes nor generation wall times establish a
refinement benefit or a simulation speedup.

The declared within-study controls match. However, later host-log inspection
found other evaluation jobs that restarted during the cohort, with unequal
exposure across arms. Treat this as shared-host development evidence, not a
strictly host-isolated result or a general skill effect. All earlier outcomes remain unchanged. Appearance is unassessed.

Evidence: :download:`comparison result <../../brainx-display-cases/controlled-snapshot-comparison-20261202/RESULT.md>`,
:download:`actual control audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/control-audit.json>`,
:download:`independent review <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/07-cortical-wave-obstacle/review/review.md>`,
:download:`before code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/07-cortical-wave-obstacle/downloads/before-skills-code-metrics-compact.zip>`,
:download:`after code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/07-cortical-wave-obstacle/downloads/after-skills-code-metrics-compact.zip>`,
and :download:`archive identities <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/07-cortical-wave-obstacle/artifact-index.json>`.

Compact packages omit raw arrays and recorder objects with explicit hashes;
complete archives remain local and have not been publicly uploaded.

Exclusive follow-up status
~~~~~~~~~~~~~~~~~~~~~~~~~~

The exclusion-guarded follow-up was stopped and archived when another project
started a Docker container during generation. No isolated pair completed.
Effect attribution remains inconclusive; continuation awaits an exclusive
execution window or a separate environment. The shared-host results above
remain unchanged and do not establish a refinement benefit.

Exclusive pre/post comparison (2026-12-02)
------------------------------------------

A new reserved-window cohort, ``evaluation-exclusive-coordinated-disk``, compares the
same frozen eight-file refinement with skills in both arms, identical within-case
prompts/configuration, the pinned runtime and one generation per snapshot.
All four generators exited before independent review. Earlier shared-host
results and interrupted attempts above remain unchanged and are not pooled.

Both snapshots receive scientific PASS. Native implementation changes from
REFUSE before to PASS after: the before arm manually builds CSR pointers and
implements an owning integration step without a verified API gap. However,
evidence changes from COMPLETE to PARTIAL. The after arm times out at its fixed
30-minute budget; its last outer handoff has no original terminal/after records.
Completed science and an inner handoff report survive, but the public report
and index remain stale. Original closure records are also absent from the
retained temporary vault; they were not reconstructed.

Both models support illustrative post-stimulus propagation, silent circular
patches and split/rejoin maps. Strong-inhibition extinction already occurs in
matched no-patch controls, so obstacle-induced extinction is not established.
This is a local native-compliance gain with an evidence/delivery regression,
not a general or overall refinement benefit.

Evidence: :download:`comparison result <../../brainx-display-cases/controlled-snapshot-comparison-20261202/RESULT.md>`,
:download:`actual control audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/control-audit.json>`,
:download:`exclusion audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/host-exclusion-audit.json>`,
:download:`independent review <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/review/review.md>`,
:download:`before code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/downloads/before-skills-code-metrics-compact.zip>`,
:download:`after code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/downloads/after-skills-code-metrics-compact.zip>`,
and :download:`archive identities <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/07-cortical-wave-obstacle/artifact-index.json>`.

Compact packages omit raw arrays and recorder objects with explicit hashes;
complete evidence remains in local indexed archives. Original workspace bytes
are unchanged. Rendered appearance remains UNASSESSED under text-only review.
