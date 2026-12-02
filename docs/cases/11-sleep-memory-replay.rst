Sleep memory replay
===================

This experiment learns a four-place route, runs matched networks through an uncued sleep period, suppresses recurrent replay in one group, and compares ordered recall after cueing only the first place.

Prompt
------

.. container:: prompt-bubble

   Teach a spiking network the sequence of four places along a route. Let it run without external input during a sleep-like period and reveal whether the route replays forward or backward. Suppress replay in a matched group and compare how well each network recalls the route afterward.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the model as a recurrent spiking place-cell circuit with plasticity across learning, sleep, and recall.
   2. Route neurons to ``brainpy-state`` and synaptic events and learning to ``brainevent``.
   3. Train four place assemblies on the ordered route ``A -> B -> C -> D``.
   4. Match learned weights, neural state, sleep inputs, and recall protocol within every pair.
   5. Gate only excitatory recurrent transmission during sleep in the suppression group.
   6. Detect forward and backward replay symmetrically from assembly threshold crossings.
   7. Calibrate a transient, non-runaway recurrent regime and keep external place cues identically zero during sleep.
   8. Save all spikes, weights, event labels, and recall scores, then reproduce summaries from the stored evidence.

Result
------

.. container:: result-lede

   Across eight matched pairs, replay-enabled sleep produces 2 forward and 0 backward route events; replay suppression produces no complete route events. Ordered recall is ``1.000`` with replay and ``0.333`` with suppression.

.. figure:: ../_static/cases/11-sleep-memory-replay/sleep-memory-replay.png
   :class: result-figure
   :alt: Sleep replay figure compares matched replay-enabled and replay-suppressed networks. The enabled condition contains ordered place-assembly events and reaches perfect ordered recall, while the suppressed condition has no complete replay and lower recall.

   Pre-sleep learned weights match within every pair, and external place-cue input remains zero throughout sleep; the intervention isolates recurrent replay transmission.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt under BrainX 2026.10.25,
``codex/gpt-6.1-sol`` and ``xhigh``. Both groups receive the same BrainSpike
migration instruction and prospective acceptance criteria. The historical
selected BrainPy-State showcase above uses a different model and assay; the
fresh pair below does not reproduce its claimed memory benefit.

The host interrupted an initial attempt because its blanket zero-input clause
conflicted with suppression/sham interventions. That attempt had no captured
scientific execution and is archived without scoring. Both groups started afresh
with the clarified common contract: zero external input in intact sleep, and
only declared, recorded interventions in suppression/sham branches, without an
external replay cue or imposed route order. The original prompt bytes, skill
snapshot, order and other criteria are unchanged.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Training spikes reconstruct online weight changes and acquired recall
      of 22/24, 23/24 and 23/24, versus zero untrained. Intact sleep has **zero**
      exact forward or reverse replays; the frozen-plasticity branch has four
      forward events. Fresh post-sleep recall is **51/72** intact and **63/72**
      with suppression. There is no intact replay to demonstrate successful
      replay suppression, and paired recall uncertainty includes zero.

      At half timestep, seed-2001 intact recall changes **16/24 to 11/24** and
      frozen forward replay changes **3 to 0**. Three failed recorded attempts
      remain retained alongside the successful experiment.

      **Agent wall time:** 1,302.606 s.

      :download:`Bounded code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/downloads/with-skills-code-metrics-compact.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Native STDP and held-out spikes reconstruct acquired recall of 22/24,
      23/24 and 23/24, versus zero untrained. Intact sleep has **three forward**
      events across three realizations and zero reverse events. Suppression
      removes all route activity. Fresh post-sleep recall is **38/72** intact
      and **63/72** suppressed, with wide small-sample paired uncertainty.

      At half timestep, seed-2001 intact recall changes **1/24 to 16/24**;
      forward count stays one, but route activity changes 114 to 84 spikes.
      Custom physical current envelopes lack the required checked BrainTools
      API-gap and parity evidence; retained scientific observables reconstruct.

      **Agent wall time:** 959.778 s.

      :download:`Code, metrics and retained small files (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/downloads/without-skills-code-metrics.zip>`.

The reviewer reconstructed acquisition, exact-order replay and shuffle counts,
fresh recall, State resets, frozen weights and half-step sensitivity. All 230
with-skills and 186 without-skills referenced recorder objects were hash-verified.
Actual intact external inputs are zero, and branches start from matched acquired
checkpoints. Shams are not activity-matched controls that isolate replay
mediation. No direction of memory effect or replay-specific causation is
established. The overall scientific outcome is **PARTIALLY_SUPPORTED**; task
acceptance passes because the predeclared contract permits honest negative and
inconclusive outcomes.

Both half-step checks use the same acquired weights and matched physical
protocols, but different stochastic paths. They cannot separate stochastic-path
variation from deterministic discretization error or establish training
convergence. Three sleep/recall realizations from one acquired checkpoint do not
establish across-training or biological-population generalization. Different
circuits, replay detectors and workloads prevent direct cross-group effect-size
comparison. This single development pair estimates no general skill advantage;
shared-host wall times are not simulation speedups. Figure appearance was not
visually reviewed.

The with-skills ZIP is a bounded code/metric package that omits raw binary
arrays and recorder objects, including small files, with every omission and hash
listed in its manifest. The without-skills download includes all recorded group files.
The original larger with-skills download and both complete archives remain
local; complete archives have not been publicly uploaded. The artifact index
records package scope and full-archive hashes. Generated source and scientific
outputs were preserved without repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/11-sleep-memory-replay-corrected/artifact-index.json>`,
:download:`prospective sleep-contract correction
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/corrections/sleep-contract/correction.json>`.
