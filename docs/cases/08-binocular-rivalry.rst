Binocular rivalry
=================

This experiment models two continuously driven visual populations whose competition, fatigue, and noise produce alternating percepts. It maps the mechanism across a population of simulated observers instead of relying on one trace.

Prompt
------

.. container:: prompt-bubble

   Model two competing visual populations, one seeing vertical stripes and the other horizontal stripes. Present both continuously so perception alternates between them, then simulate many observers with different adaptation and noise levels and explain what controls how long each percept dominates.

Agent decision path
-------------------

.. container:: agent-trace

   1. Classify the task as population-level perceptual competition.
   2. Route competition to ``brainmass`` and mutable adaptation and noise to ``brainstate``.
   3. Select two reduced Wong–Wang populations with mutual inhibition and equal continuous drive.
   4. Add a slow self-adaptation current and Ornstein–Uhlenbeck current noise.
   5. Define dominance with a fixed hysteresis threshold after a discarded transient.
   6. Map 12 independent observers over a ``5 x 5`` adaptation and noise grid.
   7. Use ``for_loop`` for time and state-aware ``vmap`` for observer lanes.
   8. Store observer-level metrics and verify alternation, occupancy, and nonblank artifacts.

Result
------

.. container:: result-lede

   All 300 observers alternate. Mean dominance falls from ``2.46 s`` to ``1.29 s`` as adaptation increases and from ``2.03 s`` to ``1.43 s`` as noise increases. Equal drive produces ``50.31%`` vertical occupancy.

.. figure:: ../_static/cases/08-binocular-rivalry/binocular-rivalry.png
   :class: result-figure
   :alt: A rivalry trace switches between vertical and horizontal population dominance, paired with a heat map showing shorter dominance duration at stronger adaptation and noise.

   Stronger adaptation accelerates winner fatigue; stronger noise increases escape from the current attractor.

Retest after native API refinement
----------------------------------

This fresh execution uses the revised skills and retains the original prompt,
case setup, acceptance and group order. The model, ``xhigh``, image and
per-group limits remain fixed. Two case pairs share the host instead of three;
this is a new execution baseline. Earlier results below remain unchanged.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS with a restricted scientific claim.
      Native implementation: PASS. Evidence completeness: COMPLETE.**

      Constant bilateral input produces internal dominance switching.
      Three grid conditions satisfy the declared alternation rule for all
      primary observers; weak adaptation/low noise satisfies it for only
      two of three. Matched noise-free strong-adaptation controls switch,
      while adaptation-removed controls mostly stay locked.

      The weak/low-noise condition has **73.0%** completed-duration mean
      sensitivity at half timestep. Only four versus five of six observer
      means are defined. Finite-ensemble variability and discretization
      cannot be distinguished here, so its precise duration remains
      unresolved. The other independent-grid mean changes are about
      +0.59%, -0.52% and +4.28%. Deterministic duration changes are about
      0.201%, with accumulated switch displacement up to 0.254 s.

      The implementation uses BrainTools ``Uniform`` and the columnwise
      Pearson API. Its native implementation passes; the previous
      correlation-diagnostic boundary gap is absent in this generation.

      **Agent wall time:** 1,378.292 s.

      :download:`Retest code and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      All **24** main observers alternate; noise-free controls also
      alternate. All adaptation-removed controls retain zero switches and
      boundary-censored episodes, without invented infinite durations.
      All 132 long-run traces reproduce their principal saved metrics.

      Stochastic mean-rate and duration changes remain below 2% at half
      timestep; CV sensitivity reaches -8.70%. Deterministic switch counts
      are unchanged, with maximum ordered timing shifts of 0.004 and 0.006 s.

      Initial activity is newly sampled with NumPy uniform draws without
      checking the routed BrainTools initializer boundary or its parity.
      The native refusal does not demonstrate a corrupted scientific result:
      initial values, seeds, matched controls and trajectories are retained.
      Three failed recorded attempts remain available.

      **Agent wall time:** 989.676 s.

      :download:`Retest compact code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/downloads/without-skills-code-metrics-compact.zip>`.

The independent reviewer reconstructed percept labels, intervals, censoring,
principal statistics, State and units parity, and OU innovation scaling from
saved arrays. It also verified recorder coverage and captured hashes. Earlier
timestamp-offset runs, their corrected successors, failed validations and
failed analysis/export attempts remain intact. Its overall scientific outcome
is **PARTIALLY_SUPPORTED**, reflecting the unresolved with-skills rare regime;
per-group native implementation and evidence completeness remain separate.

The groups use different models, parameters and analysis windows (110 versus
100 seconds). Their durations, wall times and outcomes are not measures of a
general skill advantage or simulation speedup. Neither is calibrated to human
rivalry measurements. Figure appearance was not inspected.

The with-skills light package omits files larger than 8 MiB. The compact
without-skills package additionally omits binary arrays, recorder objects and
archives, individually listed in ``OMITTED-ARTIFACTS.json``. Complete local
archives retain all recorded bytes and are indexed by hash; they have not
been publicly uploaded.

Retest evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/review/review.md>`,
:download:`measurements
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/native-boundaries-retest-20261201/08-binocular-rivalry/artifact-index.json>`.

Paired evaluation: protocol v2
------------------------------

This new development pair uses the unchanged original prompt and a common
predeclared contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``.
The historical 300-observer showcase above is separate from these new models,
observer grids and duration definitions. Both new groups have six grid
observers per cell, totaling 24, and retain controls and fine-step evidence.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      All **24** grid observers alternate under constant bilateral drive.
      Within this model, observer means of complete dominance intervals
      range from 1.5296 s at low adaptation/noise to 0.2148 s at high
      adaptation/noise. Noise-free adaptation supports switching; removing
      both adaptation and noise leaves controls locked. Undefined locked
      durations and censored intervals remain explicit.

      Half-step stochastic mean sensitivity reaches **3.471%**. Repeated
      deterministic controls and root-2001 smoke reuse are disclosed;
      root 2002 supplies independent operational confirmation. Both analysis
      versions are retained.

      The native refusal concerns ``np.corrcoef`` in a noise-lag diagnostic
      without the required check against BrainTools' functional-connectivity
      API. The reviewer found no resulting scientific error.

      **Agent wall time:** 1,354.388 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      All **24** grid observers alternate. Within this model, observer
      Kaplan-Meier restricted mean durations through 10 s range from
      1.0148 s at low adaptation/noise to 0.2622 s at high adaptation/noise.
      Noise-free adaptation and high-noise adaptation-removed controls
      support two switching routes; both-removed controls remain locked.
      Controls share settings and initialization distributions, with
      independent lane streams rather than exact paired counterfactuals.

      Half-step restricted-mean sensitivity reaches **2.414%**. The
      deterministic representative has 134 versus 135 switches, with
      median duration 0.798 versus 0.794 s, but switch displacement reaches
      0.715 s. Stable duration summaries do not imply identical trajectories.

      The native refusal concerns direct NumPy uniform initialization
      without the required check against ``braintools.init.Uniform``.
      Saved initialization and scientific comparisons remain reproducible.

      **Agent wall time:** 1,082.961 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/downloads/without-skills-code-metrics-compact.zip>`.

The reviewer reconstructed percept labels, intervals, switches, censoring and
principal statistics for all 192 with-skills evaluation/control trajectories
and 110 without-skills evaluation/deterministic trajectories. Operational RNG,
OU noise scaling, replay, State isolation, recorder coverage and object hashes
were checked independently. Failed serialization attempts and earlier analyses
remain preserved.

The duration estimands differ: complete-interval observer means with Student-t
intervals versus Kaplan-Meier restricted means with bootstrap intervals. Their
magnitudes cannot be compared as group performance. Native-policy refusals
remain separate from scientific task completion and evidence completeness.
Neither model is calibrated to human rivalry. One pair on a previously refined
case, different workloads and shared-host contention establish no general
skill advantage or simulation speedup. Figure appearance was not reviewed.

The with-skills download omits files larger than 8 MiB. The without-skills
download is a bounded code/metric package: binary raw arrays, recorder objects
and archives are omitted and individually indexed in ``OMITTED-ARTIFACTS.json``.
Its original much larger light export remains local. Complete local archives
retain all recorded evidence with hashes in the artifact index; these full
archives have not been publicly uploaded.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/08-binocular-rivalry/artifact-index.json>`.


Post-review coupled-noise diagnosis (2026-12-02)
------------------------------------------------

This separate fixed-model diagnostic retains the old 73% rare-regime
sensitivity and all original judgments. Full 120 s replay of the six old
observers at both timesteps reproduces activity, adaptation and noise with
zero maximum difference. A public-API witness verifies the original exponential
OU drift before coupling saved fine Wiener increments across timesteps.

The predeclared six new coupled paths run for 600 s at 1/0.5/0.25 ms from the
same saved initial States, retaining the original 120 s prefix. At 600 s all
six observers meet the alternation rule; adjacent-step population duration
and rate changes are about **1%**, below the original 20% sensitivity flag.
The 120 s prefix meets the rule in only five of six observers at every step
and has substantially wider observer variation. Individual switch counts
still differ, including two extra middle-step switches for one observer.

These six paths support a smaller numerical step effect under controlled
noise, with rare-event sampling an important uncertainty. They do not identify
the unique cause of the old difference, validate the old observers retroactively,
or establish general convergence. No seed was selected after observing results,
and the fixed duration and thresholds were unchanged. This is not a skill-effect
comparison or a human rivalry calibration.

Evidence: :download:`diagnostic report
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/REPORT.md>`,
:download:`frozen diagnostic protocol
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/protocol.json>`,
:download:`observer and censoring summary
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence/workspace/results/rivalry-summary.json>`,
:download:`independent diagnostic review
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/reviews/convergence/iteration-2/review.md>`,
:download:`bounded code and summaries
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence/convergence-code-summary.zip>`,
and :download:`complete archive identity and omissions
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence/export-manifest.json>`.

The complete local archive retains every full-resolution trajectory, actual
noise input, fine Wiener increment, failed attempt and recorder object. The
public ZIP omits raw arrays and objects, with each omission hashed and listed.

The first review verified the numerical diagnosis but refused a missing
external-input capability-gap assessment. The :download:`retained first review
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/reviews/convergence/iteration-1/review.md>`,
:download:`capability-gap assessment
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence-revision-2/CAPABILITY_GAP.md>`,
and final review retain this distinction; the original paired native verdicts
remain unchanged.

The :download:`native input follow-up
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/convergence-revision-2/REPORT.md>`
replaces the external filtering boundary with a BrainMass Simulator and
unit-aware BrainState integration. All saved Wiener inputs and all native
OU outputs across six observers, two populations, three steps and 600 s are
retained. Maximum input differences from the historical arrays are below
2.5e-15, within the predeclared 1e-12 tolerance. This is input-boundary parity;
the original neural simulations were not rerun.

Download the :download:`native generator and checks
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence-revision-2/native-inputs-code-summary.zip>`
and :download:`native-input archive identities and omissions
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/convergence-revision-2/export-manifest.json>`.



Controlled pre/post skill snapshot comparison (2026-12-02)
----------------------------------------------------------

A new matched-protocol contrast runs the frozen after-refinement snapshot
first and the before-refinement snapshot second. Both arms have BrainX skills,
the same original prompt bytes and common contract, pinned runtime/model and
recording tools, four CPUs, eight GiB and one active generator. Actual exposure,
command, configuration and interval checks pass.

Both arms receive **Scientific task: PASS. Evidence completeness: COMPLETE.**
Before receives **Native implementation: PASS**; after receives **REFUSE**.
The after analysis still uses ``np.corrcoef`` for a lagged-noise diagnostic
without the routed BrainTools comparison or a capability-gap justification.
The independent reviewer found no resulting scientific error. Before has no
Pearson diagnostic and declares native Gaussian initialization; after adopts
Uniform for its different bounded initialization. These are not comparable
API-presence success counts.

A separate read-only witness on actual after-arm noise compares 99,900 aligned
pairs per orientation. BrainTools and NumPy coefficients differ by at most
2.22e-16, supporting applicability of the owning API. Generated analysis was
not repaired and the original refusal remains intact.

Declared controls match, but later host-log inspection found restarted external
evaluation jobs with unequal exposure across arms. Strict host isolation is
not established, and these observations do not demonstrate refinement effectiveness. Neither different
duration estimands nor one generation per snapshot establishes a general
effect or speedup. Original studies and verdicts remain unchanged; rendered
appearance remains unassessed.

Evidence: :download:`comparison result <../../brainx-display-cases/controlled-snapshot-comparison-20261202/RESULT.md>`,
:download:`actual control audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/control-audit.json>`,
:download:`independent review <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/08-binocular-rivalry/review/review.md>`,
:download:`Pearson applicability witness <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/parent-verification/pearson-applicability.json>`,
:download:`before code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/08-binocular-rivalry/downloads/before-skills-code-metrics-compact.zip>`,
:download:`after code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/08-binocular-rivalry/downloads/after-skills-code-metrics-compact.zip>`,
and :download:`archive identities <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready/08-binocular-rivalry/artifact-index.json>`.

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

Both snapshots receive scientific PASS, native PASS and COMPLETE evidence.
Both reproduce illustrative rivalry, matched mechanism removals and retained
fine-step checks; neither has converged precise long-horizon deterministic
switch phase. Duration and sampled-regime claims remain supported within the
declared models. Different operating points and workloads do not rank skill
quality or establish simulation speedup.

The after arm uses BrainTools Uniform initialization; the before arm legitimately
uses Gaussian BrainState randomness. Neither claims Pearson correlation; the
after arm's lag-product moment is a different statistic. An unnecessary Pearson
diagnostic is not required. This pair shows no acceptance gain and cannot
establish a general skill effect.

Evidence: :download:`comparison result <../../brainx-display-cases/controlled-snapshot-comparison-20261202/RESULT.md>`,
:download:`actual control audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/control-audit.json>`,
:download:`exclusion audit <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/host-exclusion-audit.json>`,
:download:`independent review <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/08-binocular-rivalry/review/review.md>`,
:download:`before code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/08-binocular-rivalry/downloads/before-skills-code-metrics-compact.zip>`,
:download:`after code/metrics <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/08-binocular-rivalry/downloads/after-skills-code-metrics-compact.zip>`,
and :download:`archive identities <../../brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-exclusive-coordinated-disk/08-binocular-rivalry/artifact-index.json>`.

Compact packages omit raw arrays and recorder objects with explicit hashes;
complete evidence remains in local indexed archives. Original workspace bytes
are unchanged. Rendered appearance remains UNASSESSED under text-only review.
