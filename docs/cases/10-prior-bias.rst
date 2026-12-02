Prior bias
==========

This experiment tests whether a small prior changes choices mainly when sensory evidence is ambiguous. It measures the psychometric effect and the throughput of the compiled stateful rollout.

Prompt
------

.. container:: prompt-bubble

   Does a small prior bias change a decision mainly when the evidence is ambiguous? Build a noisy two-choice brain circuit, compare unbiased and slightly biased decisions from weak to strong evidence, show several choices unfolding, and plot the resulting choice probabilities and measured simulation speed.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the task as a point-neuron stochastic decision circuit.
   2. Route two LIF choice populations to ``brainpy-state`` with recurrent excitation and mutual inhibition.
   3. Define the prior as ``+0.006 nA`` against evidence from ``-0.030`` to ``+0.030 nA``.
   4. Give every evidence, prior, and trial lane independent neural and random state.
   5. Use ``for_loop`` for evidence accumulation and ``vmap2`` for the trial ensemble.
   6. Compile the complete reset-and-rollout operation with state-aware ``jit``.
   7. Separate first-call throughput from steady compiled throughput.
   8. Check that ambiguous-evidence choice shifts exceed strong-evidence shifts.

Result
------

.. container:: result-lede

   Mean prior-induced choice shift is ``0.245`` under ambiguous evidence and ``0.002`` under strong evidence. Measured throughput is ``1,177 decisions/s`` including compilation and ``1,671 decisions/s`` after compilation on the recorded machine.

.. figure:: ../_static/cases/10-prior-bias/prior-bias.png
   :class: result-figure
   :alt: Several noisy choice trajectories lead into psychometric curves for unbiased and biased decisions, followed by bars for first-call and compiled decision throughput. The curves separate near ambiguous evidence and converge under strong evidence.

   The behavioral effect and measured execution rate are reported in the same experiment without conflating first-call and steady compiled timing.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. Both groups
receive the same BrainSpike migration instruction. This is separate from the
historical BrainPy-State showcase above. Each generated circuit has its own
predeclared readout, weak/strong subsets and contrast definition.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: PARTIAL.**

      Independent reconstruction of **2,688** condition-trials supports a
      larger prior effect near ambiguity at the primary timestep. Unbiased
      strong-evidence accuracy is 256/256; zero evidence gives 62 right and
      66 left choices. Half-step choices agree in **80/81** representatives,
      with maximum decision-time change 36 ms. Isolated/batched State parity
      and five synchronized warm timings are retained.

      The original canonical demonstration saved only a printed 39-spike
      total and shape, without numerical trajectories. Its later component
      replay is separate evidence and cannot recover the missing history.
      Evaluation, fine-step, parity and timing arrays support the scoped result.

      **Agent wall time:** 934.153 s.

      :download:`Bounded code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/downloads/with-skills-code-metrics-compact.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Independent reconstruction of **1,344** condition-trials supports a
      larger prior effect near ambiguity at the primary timestep. Unbiased
      strong-evidence accuracy is 256/256; zero evidence gives 29 A and 35 B
      choices. Half-step choices agree in **20/22** representatives, with
      maximum decision-time change 274.7 ms; the two changed entries share
      one physical noise path. Batched/isolated and public-lifecycle adapter
      checks, together with five warm timing samples, remain retained.

      External initialization, noise and stimulus construction lacks the
      required checked BrainTools API-gap assessment, including
      ``braintools.input.Constant`` for deterministic epochs. This is a
      separate native-policy finding, without an observed scientific defect
      in the matched-noise experiment.

      **Agent wall time:** 760.386 s.

      :download:`Bounded code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/downloads/without-skills-code-metrics-compact.zip>`.

Both circuits use recurrent point-neuron activity rather than prescribed choice
labels, with priors of +/-6 pA against maximum evidence magnitude 60 pA. The
reviewer reconstructed choices, cell probabilities, paired bootstrap contrasts
and numerical checks, and verified all 147 with-skills and 165 without-skills
recorder objects. The scientific outcome is **SUPPORTED** at the declared primary
timesteps; representative sensitivity checks do not establish full psychometric
convergence. Overall structural capture completeness does not repair the
with-skills demonstration's missing raw trajectories.

Contrast definitions and strong-evidence subsets differ, so effect sizes are
not directly comparable. The measured simulation timings also differ in model,
timestep, precision and workload. Neither those timings nor shared-host agent
wall times establish a cross-group speedup or general skill advantage. These
illustrative additive-current interventions do not establish biological
Bayesian computation or the necessity of recurrence. Figure appearance was not
visually reviewed.

Published ZIPs contain bounded code and metrics. They omit raw binary arrays
and recorder objects, including small files; every omission is listed with its
hash in the ZIP manifest. The original larger download packages and complete
archives remain local and have not been publicly uploaded. The artifact index
links both package forms to the complete archives. Generated source and
scientific outputs were preserved without repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/expansion-three-20261201/10-prior-bias-ambiguous-evidence/artifact-index.json>`.
