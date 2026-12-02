Alpha rhythm
============

This experiment constructs an interpretable cortical population rhythm and measures what changes when inhibition is weakened. The evidence combines time-domain traces, spectra, alpha-band power, and sensitivity to initial conditions.

Prompt
------

.. container:: prompt-bubble

   Create a resting cortical circuit that produces an alpha-like brain rhythm, then weaken inhibition and show how the simulated EEG changes.

Agent decision path
-------------------

.. container:: agent-trace

   1. Classify the model as aggregate cortical-population dynamics.
   2. Route the model to ``brainmass`` with ``brainstate`` transforms and ``brainunit`` quantities.
   3. Select ``JansenRitStep`` and its interpretable ``E - I`` EEG proxy.
   4. Define weaker inhibition as a reduction in inhibitory gain ``Ai``.
   5. Map two inhibition levels across three matched initial conditions.
   6. Run the six complete trajectories through one ``for_loop`` and ``vmap`` workflow.
   7. Keep millivolt quantities through simulation and convert only at the spectral boundary.
   8. Discard the transient, compute Welch spectra, and verify the script by full execution and compilation.

Result
------

.. container:: result-lede

   The baseline settles at an ``11.0 Hz`` alpha rhythm with about ``1.25 mV RMS``. Reducing inhibitory gain from ``22.0`` to ``17.6 mV`` suppresses the oscillation below the predefined ``0.001 mV RMS`` reporting floor in all three initial conditions.

.. figure:: ../_static/cases/05-alpha-rhythm/alpha-rhythm-comparison.png
   :class: result-figure
   :alt: Four-panel alpha-rhythm comparison with matched EEG traces, power spectra, alpha-band power, and signal amplitude. The baseline shows an 11 hertz peak while the weakened-inhibition condition is suppressed across initial states.

   The trace, spectrum, and sensitivity panels report the same condition contrast rather than relying on a selected waveform alone.

Skill/no-skill comparison
--------------------------

The protocol-v2 pair started on 1 December 2026 with ``codex/gpt-6.1-sol``,
``xhigh`` reasoning, Codex CLI 0.166.0 and the same pinned BrainX image.
Each fresh agent received the original prompt plus the same predeclared
scientific, native-implementation and evidence-retention contract. Only one
group received BrainX skills. Each generation had four CPUs, 8 GiB memory
and a 30-minute limit; the with-skills group ran first.

Both new implementations produced a 10.5 Hz population-voltage rhythm, then
suppressed its oscillatory component after reducing ``Ai`` from 22 to
17.6 mV. The independent reviewer reconstructed spectra and metrics from
saved arrays, verified matched initialization and no-change controls, and
checked retained half-timestep data. The historical showcase above is a
separate experiment.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      .. container:: pending-label

         Reviewed v2 · one generation

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Baseline calibration selected 150 Hz tonic drive. The representative
      baseline has 0.861 mV² alpha power and 0.928 mV AC RMS; weakened
      inhibition falls below the declared oscillation floors. Three initial
      conditions passed; deterministic repeat runs add no stochastic samples.

      **Agent wall time:** 1,399.750 s (23 min 19.750 s), including a recorded
      connection retry. The native band-power boundary has documented API and
      numerical comparison evidence.

      :download:`Code, metrics and evidence index (ZIP)
      <../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      .. container:: pending-label

         Reviewed v2 · one generation

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Baseline calibration selected 140 Hz drive. Representative alpha power
      is 0.768 mV² and AC RMS is 0.877 mV. All five evaluated initial
      conditions show suppression after weakening; raw unfavorable
      calibration and fine-step arrays are retained.

      **Agent wall time:** 737.220 s (12 min 17.220 s).

      The native-policy refusal concerns a missing capability-gap assessment
      for host band-power reduction. Independent reconstruction supports the
      numerical powers and scientific effect.

      :download:`Code, metrics and evidence index (ZIP)
      <../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/downloads/without-skills-code-metrics.zip>`.

Scientific success, native policy and evidence completeness are separate
predeclared dimensions. Both groups preserved their failed captured commands
and all required numerical evidence; file-hash integrity alone was not used
as proof of completeness. The groups chose different calibrated operating
points and analysis definitions. Their wall times describe generation and
verification workloads, not simulation speedups. One pair on a previously
refined case establishes no general skill advantage.

The ZIPs contain code, metadata, logs and files up to 8 MiB. Larger numerical
arrays remain in complete local archives listed by SHA-256 in the artifact
index; public raw-data publication is pending. Figures were checked through
text/source and numerical data, with no visual inspection.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/review/protocol-reviewed.json>`,
:download:`shared instructions
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/common-instructions.txt>`,
:download:`independent three-dimension review
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/measurements.json>`,
:download:`artifact hashes and local archive index
<../../brainx-display-cases/paired-evaluation/cross-scale-20261201/05-alpha-rhythm/artifact-index.json>`.
