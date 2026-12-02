Seizure recruitment
===================

This experiment asks when a finite burst remains focal and when directed coupling recruits a chain of neighboring regions. The classification is tied to continuous regional activity and onset times.

Prompt
------

.. container:: prompt-bubble

   Start a seizure-like burst in one brain region and show when it remains local and when it recruits neighboring regions.

Agent decision path
-------------------

.. container:: agent-trace

   1. Classify the task as aggregate multi-region dynamics.
   2. Route regional activity and coupling to ``brainmass``.
   3. Select a four-region ``FitzHughNagumoStep`` chain with directed additive coupling.
   4. Deliver a finite pulse only to region 0 and preserve a fixed-capacity delay history.
   5. Define recruitment before the sweep as ``V >= 0.5`` for at least ``1 ms``.
   6. Map coupling, propagation delay, and pulse amplitude across complete independent rollouts.
   7. Keep delay and duration unit-bearing while retaining peak activity and onset for every region.
   8. Verify delay phase and ordered recruitment with focused tests.

Result
------

.. container:: result-lede

   At coupling ``0.15`` and pulse ``0.35``, only region 0 is recruited. At coupling ``0.45`` and pulse ``0.50``, all four regions recruit in order at ``6.4``, ``9.5``, ``12.8``, and ``16.5 ms``. The sweep evaluates 80 parameter combinations.

.. figure:: ../_static/cases/06-seizure-recruitment/seizure-recruitment.png
   :class: result-figure
   :alt: Regional activity traces for focal and spreading cases alongside parameter sweeps. The focal case activates only region zero, while the spreading case crosses the recruitment threshold sequentially across four regions.

   Ordered onset times distinguish propagation from simultaneous activation, while the sweep shows where distal recruitment is absent or present.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. Both
implementations use illustrative Epileptor population dynamics. This is a
separate experiment from the historical FitzHughNagumo showcase above.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Independent recalculation confirms eight local-only and twelve full-chain
      recruitment conditions in the 20-condition factorial. All ten no-input
      controls remain quiet. Fifteen matched half-step representatives retain
      their recruitment labels, with maximum onset change **0.10 ms**;
      waveforms and discharge counts are not identical.

      **Agent wall time:** 1,161.686 s.

      :download:`Code, metrics and retained small files (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      The primary factorial has four local-only, ten neighbor-recruited and
      two route-only outcomes. An explicitly outcome-informed weak-coupling
      supplement adds eight local-only conditions; it is separate from the
      primary sweep. All twelve no-input controls remain quiet. Twenty-four
      half-step representatives retain labels, with maximum onset change
      **0.10 ms**. NumPy uniform initialization lacks the required checked
      BrainTools capability-gap and parity documentation; no scientific defect
      was found in the retained, matched initial arrays.

      **Agent wall time:** 965.889 s.

      :download:`Code, metrics and retained small files (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/downloads/without-skills-code-metrics.zip>`.

The reviewer reconstructed recruitment, physical delay delivery, downstream
zero-input controls and half-step metrics from raw arrays, and verified all
132 with-skills and 70 without-skills referenced recorder objects. Rejected
spontaneous calibration activity and unfavorable route-only outcomes remain
retained. The formal combined refusal concerns the separate native-policy
finding; the scientific outcome is **SUPPORTED** for both groups.

These models are illustrative, without validated biological or clinical
correspondence. Three small initial perturbations and selected half-step checks
do not establish broad robustness or convergence of every sweep cell. Different
protocols, selected representatives and the disclosed supplement prevent direct
cross-group effect-size comparisons. One development pair establishes no general
skill advantage. Shared-host wall times are not simulation speedups; visual
appearance was not reviewed.

Downloads retain code, metrics and small evidence files; large arrays and
recorder objects remain in complete local archives. The artifact index and any
ZIP omission manifest describe the package scope. Complete archives have not
been publicly uploaded. Generated source and scientific outputs were preserved
without repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/06-seizure-recruitment/artifact-index.json>`.
