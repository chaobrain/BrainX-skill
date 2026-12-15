Spike-frequency adaptation
==========================

This experiment isolates the slow current that turns rapid initial firing into adaptation during steady input. It uses a conductance-based cell, changes one mechanism, and checks the causal result in voltage, calcium, and interspike intervals.

Prompt
------

.. container:: prompt-bubble

   Show why a neuron fires quickly at first but gradually slows during a steady input, then remove its adaptation current and reveal what changes.

Agent decision path
-------------------

The agent first resolves the biological scale, then opens only the BrainX layers needed to construct and verify the ablation.

.. container:: agent-trace

   1. Classify the model as one isopotential conductance-based cell.
   2. Route cellular dynamics to ``braincell`` and state and units to ``brainstate`` and ``brainunit``.
   3. Select dynamic calcium plus ``AHP_De1994`` through ``MixIons(k, ca)``.
   4. Define the controlled ablation as ``g_AHP = 0`` with all other parameters fixed.
   5. Place adaptation strength and input current on independent condition axes.
   6. Evolve every condition with ``for_loop`` and summarize traces with nested ``vmap`` calls.
   7. Add a matched holding current so every stimulus starts from a quiet baseline.
   8. Record voltage, calcium, spike count, and first-to-last interspike interval.

Result
------

.. container:: result-lede

   At ``10 uA/cm^2``, the AHP-present cell slows from an ``11.96 ms`` to ``20.52 ms`` interspike interval and fires 27 spikes. With AHP removed, the interval stays nearly constant and the cell fires 46 spikes.

.. figure:: ../_static/cases/01-spike-frequency-adaptation/spike-frequency-adaptation.png
   :class: result-figure
   :alt: Five-panel comparison showing membrane voltage, intracellular calcium, interspike intervals, AHP ablation, and the input-by-adaptation sweep. The AHP-present condition accumulates calcium and lengthens its firing intervals; the removed condition remains tonic.

   Calcium provides the slow signal. Nonzero AHP conductance converts it into an outward current that progressively lengthens the firing interval.

.. _with-brainx-skill-without-skill-comparison:

With and without BrainX Skill
-----------------------------

.. container:: result-lede

   With BrainX Skill, the model showed stronger sustained adaptation and passed **7 of 7** independent checks. Setting only the AHP conductance to zero removed the slowing even though calcium still accumulated, identifying AHP feedback as the cause in this model. Halving the timestep preserved the spike counts.

.. list-table::
   :header-rows: 1
   :widths: 48 26 26

   * - First 500 ms at 10 µA/cm²
     - With BrainX Skill
     - Without BrainX Skill
   * - Median interval growth with AHP intact
     - **+25.7%**
     - +5.9%
   * - Median interval growth after ablation
     - +0.04%
     - 0.00%
   * - Spike count (intact → ablated)
     - 28 → 36
     - 29 → 35

The without-skill run showed the same effect direction and passed **5 of 7** checks. It fell short on the size of the slowing and the reduction in slowing after ablation.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX Skill**

      .. image:: ../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/with-skill/experiment.png
         :alt: Voltage, calcium, and interspike intervals for the with-skill run. The intervals continue to grow during the pulse when AHP is intact.

      :download:`Python script <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/with-skill/experiment.py>` ·
      :download:`Traces (.npz) <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/with-skill/traces.npz>`

   .. grid-item::

      **Without BrainX Skill**

      .. image:: ../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/without-skill/experiment.png
         :alt: Voltage, calcium, outward AHP current, and firing rate for the without-skill run. The firing rate approaches a plateau after the initial decline.

      :download:`Python script <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/without-skill/experiment.py>` ·
      :download:`Traces (.npz) <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/without-skill/traces.npz>`

.. dropdown:: Benchmark details

   One implementation per setting used the same prompt, CPU, and BrainX packages. The implementations chose different model parameters, solvers, and pulse durations. Interval growth compares the first and last quarters of the intervals in each window. The checks use the full pulses (500 ms with Skill, 700 ms without Skill).

   Generation took 398.22 s with Skill and 325.00 s without Skill. Across three fresh runs per script, median wall times were 7.36 and 6.43 s, and median peak working sets were 457.0 and 427.8 MiB, respectively.

   :download:`Measurements (.json) <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/benchmark.json>` ·
   :download:`Shared instructions <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/shared-instructions.md>` ·
   :download:`Verification script <../../brainx-display-cases/creative-experiment-verification/01-spike-frequency-adaptation/matched-benchmark-2026-12-15/verify.py>`
