Learning temporal order
=======================

This experiment trains a small spiking circuit to identify which tone arrived first, reverses the requested label mapping without rebuilding the circuit, and continues the same plasticity process until the new rule is learned.

Prompt
------

.. container:: prompt-bubble

   Teach a small spiking circuit to recognize which of two tones came first, then reverse their order and show how the circuit relearns.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the model as a point-neuron circuit with event-driven online learning.
   2. Route sensory, detector, and output neurons to ``brainpy-state`` and plastic communication to ``brainevent``.
   3. Build two sensory neurons, two trace-gated order detectors, and two output neurons.
   4. Keep the detector layer fixed and make only detector-to-output weights plastic.
   5. Train sequentially with nested ``for_loop`` calls so learned weights persist across trials.
   6. Reverse the teaching event while preserving the circuit and existing weights.
   7. Construct independent evaluation batches with ``vmap`` and native batch state.
   8. Verify acquisition, immediate reversal cost, relearning, and detector selectivity.

Result
------

.. container:: result-lede

   Accuracy moves from ``50%`` untrained to ``100%`` after acquisition, falls to ``0%`` immediately after label reversal, and returns to ``100%`` after relearning.

.. figure:: ../_static/cases/02-learning-temporal-order/temporal-order-reversal.png
   :class: result-figure
   :alt: Temporal-order learning figure shows chance performance before training, perfect acquisition, complete failure immediately after the output labels reverse, and perfect performance after continued relearning. Weight panels show the readout remapping.

   The immediate failure after reversal establishes that the original mapping was learned; the later recovery shows plastic remapping in the same circuit.

Skill/no-skill comparison
--------------------------

The protocol-v2 pair started on 1 December 2026 with ``codex/gpt-6.1-sol``,
``xhigh``, Codex CLI 0.166.0 and one pinned BrainX image. Both agents received
the original prompt and the same predeclared three-dimension contract. The
shared version note maps the historical ``brainpy-state`` hint to BrainSpike.
Only one group received the frozen skills; the without-skills group ran first.
Each generation had four CPUs, 8 GiB memory and a 30-minute limit.

Reversal means swapping the AB/BA-order-to-output-label association while
preserving the architecture, sensory distribution and acquired weights.
Both fresh six-neuron implementations use engineered temporal features and
supervised persistent output-synapse learning. The historical showcase above
is separate from this pair; neither new model learns temporal features from
scratch or establishes acoustic/biological generalization.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      .. container:: pending-label

         Reviewed v2 · one generation

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Held-out accuracy is **50% → 100% → 0% → 100%** across untrained,
      acquired, immediate-reversal and relearned checkpoints, for both
      evaluation seeds. Each seed/checkpoint has 128 balanced trials.
      The fixed schedule uses 80 acquisition and 80 reversal trials.

      Matched frozen weights prevent relearning. A representative half-step
      check changes none of 128 decisions; matched spike times move by up
      to 0.5 ms. The one-grid-step scheduling delay also halves.

      **Agent wall time:** 987.688 s (16 min 27.688 s).

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      .. container:: pending-label

         Reviewed v2 · one generation

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Accuracy follows the same **50% → 100% → 0% → 100%** sequence,
      with 256 balanced trials per seed/checkpoint. Training uses 96
      acquisition and 96 reversal trials. The frozen reversal branch stays
      at 0%; a complete repeat reproduces all 450 numerical arrays.

      Halving the timestep changes none of 2,048 checked decisions or output
      counts. Matched spike times move by up to 0.25 ms; trajectories are
      not identical.

      **Agent wall time:** 614.948 s (10 min 14.948 s).

      The native-policy refusal concerns direct NumPy physical-weight
      initialization without the required checked BrainTools initializer
      boundary justification. Its initial weights and subsequent learning
      remain preserved and scientifically reconstructible.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/downloads/without-skills-code-metrics.zip>`.

The independent reviewer decoded predictions directly from raw output spikes,
recomputed balanced accuracy and timestep-level learning updates, and checked
weight continuity, matched frozen controls and complete recorder coverage.
Untrained 50% performance is the disclosed silent-output/tie baseline.
Acquired and immediate-reversal spikes and weights match; only targets change.

Scientific completion, implementation policy and evidence completeness remain
separate dimensions. The half-step tests establish inference-decision
stability; half-step learning was not tested. Different training lengths,
decision windows, sample sizes and numerical settings prevent a simulation
speed comparison. One pair on a previously refined development case supports
no general skill-effect claim. Figure appearance was not visually reviewed.

The exporter omits files larger than 8 MiB; no file in either recorded group
exceeded that threshold, so these packages include all recorded group files.
Complete local backup archives and their SHA-256 hashes are also indexed.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/review/protocol-reviewed.json>`,
:download:`shared instructions
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/common-instructions.txt>`,
:download:`independent three-dimension review
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/measurements.json>`,
:download:`artifact hashes and local backup index
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/02-learning-temporal-order/artifact-index.json>`.
