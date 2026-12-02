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

Skill/no-skill comparison
--------------------------

The 1 December 2026 single-pair pilot used two fresh agent sessions with
``codex/gpt-6.1-sol``, ``xhigh`` reasoning, Codex CLI 0.166.0, the same frozen
BrainX image, four CPUs, 8 GiB memory and a 30-minute limit per group. Both
received the full original prompt, including its expected-package notes.
Only the with-skills session received the frozen BrainX skill tree.

Both groups produced numerical support for the illustrative adaptation/removal
task. Their new HH+M-current experiments are separate from the historical
calcium/AHP showcase above. An independent reviewer recalculated measurements
from saved traces and verified archive hashes; it did not rerun generated code
or visually inspect figures.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      .. container:: pending-label

         Reviewed pilot · one generation

      **Original task:** supported by saved numerical evidence.

      **Native-policy review:** PASS.

      **Agent wall time:** 1,118.576 seconds (18 min 38.576 s), excluding
      preflight and archival. This includes generation, exploration and checks.

      The selected condition shows ISIs increasing from 14.400 ms to a
      final-three mean of 17.093 ms. Zero adaptation conductance gives
      13.400 ms to 13.007 ms. Unfavorable regimes and fine-step traces are
      retained; seed 42 is recorded for a deterministic simulation.

      :download:`Download code, raw outputs and logs (ZIP)
      <../../brainx-display-cases/paired-evaluation/pilot-20261201/downloads/with-skills.zip>`.

   .. grid-item::

      **Without BrainX skill**

      .. container:: pending-label

         Reviewed pilot · one generation

      **Original task:** supported, with evidence-retention caveats.

      **Native-policy review:** REFUSE for manual pulse construction where
      the reviewer's policy requires a BrainTools input API. This is a separate
      implementation-policy finding, not failure of the adaptation result.

      **Agent wall time:** 792.502 seconds (13 min 12.502 s), excluding
      preflight and archival.

      Intact first/last ISIs are 12.912/15.941 ms; removal gives
      12.063/11.565 ms. Acute blockade also restores faster firing.
      Exploratory failures remain in logs, but some exploratory source/raw
      files and fine-step traces were discarded. No seed is recorded;
      initialization and drive are deterministic.

      :download:`Download code, raw outputs and logs (ZIP)
      <../../brainx-display-cases/paired-evaluation/pilot-20261201/downloads/without-skills.zip>`.

The native-input API requirement was not explicit in the frozen common
acceptance criteria. Keep that policy verdict separate from the shared
scientific-task assessment, as the reviewer's criterion-scope addendum confirms.
The groups selected different kinetics, drives, solvers, precision and analysis
windows. Their simulation runtimes and adaptation percentages are therefore
not interchangeable benchmarks. Peak memory was not measured.

This is one generation per group, in fixed with-skills-first order, on a case
previously used for skill refinement. It establishes neither a held-out result
nor a general comparative advantage. Repeated, counterbalanced generations
and explicit common implementation criteria are needed for that claim.

Evidence:
:download:`Frozen protocol
<../../brainx-display-cases/paired-evaluation/pilot-20261201/protocol.json>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/pilot-20261201/review/review.md>`,
:download:`criterion-scope addendum
<../../brainx-display-cases/paired-evaluation/pilot-20261201/review/addendum/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/pilot-20261201/measurements.json>`,
:download:`ZIP checksums
<../../brainx-display-cases/paired-evaluation/pilot-20261201/downloads/checksums.json>`.
