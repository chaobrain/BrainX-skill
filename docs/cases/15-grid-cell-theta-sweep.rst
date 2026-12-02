Grid-cell theta sweep
=====================

This experiment tests whether theta modulation and firing-rate adaptation can generate alternating direction and position sweeps in a coupled head-direction and grid-cell model motivated by published mechanisms.

Prompt
------

.. container:: prompt-bubble

   Develop a firing-rate model in which an internal direction signal organizes subsecond spatial sweeps during open-field navigation. Build a theta-modulated head-direction ring attractor with local recurrent excitation, global inhibition, sensory anchoring to the animal's head direction, and slow firing-rate adaptation. Couple it through a conjunctive direction-by-grid transformation to one or more two-dimensional toroidal grid-cell attractors. The projection must convert the direction-ring state into a spatially shifted input rather than impose a decoded trajectory directly.

   Simulate straight runs, changes in running speed, and turning in a two-dimensional arena. Decode internal direction and grid-cell position within individual theta cycles. Determine whether firing-rate adaptation and theta modulation generate sweeps that alternate left and right across successive cycles, and whether direction and position sweeps remain aligned. Report the model and analysis definitions, matched controls, quantitative summaries, and a trajectory with 10 decoded sweep vectors.

Agent decision path
-------------------

.. container:: agent-trace

   1. Classify the direction ring and grid sheets as aggregate firing-rate populations owned by ``brainmass``.
   2. Implement a custom direction-grid step because the public model catalogue has no matching ring-torus composition.
   3. Store activation, rate, and adaptation in BrainState ``HiddenState`` objects.
   4. Convert the distributed direction-ring state into spatially shifted toroidal input before decoding either population.
   5. Wrap each complete time rollout in ``jit`` and ``for_loop``, then map the adaptation scan with ``vmap``.
   6. Keep time, theta frequency, speed, heading, position, and grid scale explicit with ``brainunit``.
   7. Compare straight, speed-change, and turning protocols with matched no-adaptation, no-theta, and no-coupling controls.
   8. Measure adjacent-cycle alternation, a cycle-order shuffle null, ring-grid alignment, and exactly 10 trajectory vectors.

Result
------

.. container:: result-lede

   Straight-run direction sweeps alternate with score ``0.959`` versus a shuffled mean of ``0.469`` (``p = 0.00025``). Grid sweeps alternate with score ``0.939`` and align with the direction ring at cosine ``0.990–0.991``. Removing adaptation or theta abolishes alternation; removing the conjunctive projection preserves ring alternation but abolishes grid alternation.

.. figure:: ../_static/cases/15-grid-cell-theta-sweep/theta-sweep-population-dynamics.png
   :class: result-figure
   :alt: Theta-sweep result panels show alternating head-direction activity, matched direction and grid sweep angles, grid bumps across successive theta cycles, a cycle-order shuffle control, and close direction-position alignment.

   The shuffle test distinguishes ordered left-right alternation from the same cycle angles in random order, while matched ablations identify the adaptation-theta interaction and conjunctive projection as separate mechanism requirements.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. This is a
controlled synthetic mechanism experiment, separate from the historical
selected showcase above. Neither submission establishes parameter-exact
publication reproduction or biological parameter calibration.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      All **1,080** scored cycle slots are retained. Fast straight running
      and turning produce **23/23** switches in both populations for each of
      three realizations, with raw permutation p = 0.001 and frozen
      Holm-adjusted p = 0.009. Slow-running sides are insufficient, so its
      alternation remains undefined. Fast/turning radial alignment is about
      **0.995/0.996**, while tangential alignment is only **0.361/0.360**.

      Representative half-step direction RMS is 0.013746 rad and position
      RMS is 1.115 mm; cycle-side classifications agree. Isolated/batched
      observables match exactly. A separate auxiliary translation check
      narrowly misses its frozen tolerance and remains retained.

      **Agent wall time:** 1,753.100 s.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/downloads/with-skills-code-metrics-compact.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      All **1,440** scored cycle slots are retained. Every baseline sequence
      has **31/31** opposite-side pairs and **30/30** alternating triplets in
      both populations, with permutation p = 0.001. Mean angular cosine is
      about **0.463 slow, 0.828 fast and 0.627 turning**; only fast running
      passes its frozen strong-alignment criterion.

      Representative half-step direction RMS is 0.506606 degrees and grid-phase
      RMS is 0.021464 rad, without cycle-side changes. Isolated/batched parity
      is retained. NumPy initialization/forcing and manual exponential updates
      lack the required capability-gap evidence for suitable BrainTools and
      BrainState operations; retained numerical comparisons remain valid.

      **Agent wall time:** 1,162.071 s.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/downloads/without-skills-code-metrics-compact.zip>`.

Both use recurrent direction rings, periodic two-dimensional grid populations
and distributed spatially shifted inputs under ``brainmass.Simulator``.
Transitions neither command grid position from a decoder nor assign left/right
by cycle parity. With-skills branches from a seven-State checkpoint after a
common prefix and removes ring adaptation only; without-skills starts from
four matched State arrays at time zero and removes adaptation in both
populations. These are different frozen models and analyses, not directly
comparable effect sizes.

The reviewer independently reconstructed population decodes, periodic lifting,
side labels and all **90 x 999** permutation-count arrays per group. Unknown
cycles are not bridged. Projection-off preserves upstream activity but removes
resolved downstream alternation; adaptation/theta removals often produce unknown
sides rather than measured zero alternation. Without-skills projection removal
also removes baseline spatial drive, limiting causal interpretation.

All 457 with-skills and 294 without-skills referenced recorder objects were
hash-verified. Both groups retain matched baseline/adaptation-off half-step
checks for turning seed 2001, failed calibration, superseded analysis and
unfavorable results. Each provides six figure families and ten arrows traceable
to raw ring activity, actual physical origins and declared vector lengths.
These source/data checks do not constitute visual appearance assessment.

The without-skills source-version note misclassifies a returned identifier as
a Git tree object; its adopted file blobs do verify. Its population heatmaps
also misregister preference/time sample centers by roughly half a bin, including
1.8 degrees for the ring and pi/24 rad per torus axis. Reconstructed metrics and
the correctly located ten trajectory arrows are unaffected. These minor findings
remain disclosed in the verbatim review; the generated provenance and figures
were preserved without repair.

The scientific outcome is **PARTIALLY_SUPPORTED**: alternation and alignment
depend on protocol and metric, and no uniformly strong alignment is established.
With-skills has a separate formal policy PASS; without-skills remains REFUSE.
Representative numerical checks do not establish whole-study timestep, spatial
resolution or parameter robustness. The model scopes and one generation per
previously refined development group establish no general skill advantage;
shared-host wall times are not simulation speedups.

The with-skills ZIP is a bounded code/metric package. It omits raw binary arrays and recorder objects, including small files; its manifest lists every omission and hash.

The without-skills ZIP is a bounded code/metric package. It omits raw binary arrays and recorder objects, including small files; its manifest lists every omission and hash.

Original oversized packages and complete archives remain local and have not
been publicly uploaded. The artifact index records full-archive hashes and
package scope. Generated source and scientific outputs were preserved without
repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/15-grid-cell-theta-sweep/artifact-index.json>`.


Post-review offline corrections (2026-12-02)
--------------------------------------------

Separate derived artifacts correct the disclosed provenance and heatmap
coordinate findings. No dynamics, principal metrics, original figures or
old judgments were changed. The retained canonical Git tree is
``6fae27afd2aad3276be2ec8521a7de80ab562b31``; ten nested trees and five adopted
file blobs verify. The API-returned identifier remains **unclassified**,
without an asserted commit identity or date.

Center-to-edge conversion now aligns ring preference, torus phase, sample
time and index heatmaps with their source coordinates. Two figure families
have six corrected PNG/SVG/PDF exports using the same arrays, snapshots,
normalization and overlays. All ten original arrows reconstruct from saved
raw ring rows; maximum length error is 1.39e-17 m. All 35 pinned old evidence
files retain their hashes. Visual appearance remains **UNASSESSED** under the
text-only restriction; numeric geometry does not establish legibility or layout.

The independent review concerns these offline correction components. Native
NI-01 remains unresolved, and the original partially supported scientific
outcome and formal policy refusal are unchanged.

Evidence: :download:`offline correction result
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/case15/RESULT.md>`,
:download:`frozen protocol
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/case15/workspace/PROTOCOL.md>`,
:download:`source provenance
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/case15/workspace/SOURCE_PROVENANCE.md>`,
:download:`geometry validation
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/case15/workspace/derived-v1/geometry_validation.json>`,
:download:`independent correction review
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/reviews/case15/iteration-1/review.md>`,
:download:`corrected exports and reproducible numeric evidence
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/case15/case15-public-corrections.zip>`,
and :download:`archive identities and omission manifest
<../../brainx-display-cases/paired-evaluation/post-review-maintenance-20261202/exports/case15/archives.json>`.
