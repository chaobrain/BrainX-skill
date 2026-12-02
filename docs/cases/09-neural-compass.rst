Neural compass
==============

This experiment builds a spiking ring attractor that stores heading as an activity bump, integrates a dark turn, and then maps recovery after a sector of the ring is silenced.

Prompt
------

.. container:: prompt-bubble

   Build a ring of head-direction neurons that holds an activity bump like an internal compass. Point it north, rotate the animal in darkness, and show whether the bump follows the turn. Then silence a wedge of the ring and test every starting direction to discover when the compass recovers or fails.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the mechanism as a point-neuron recurrent attractor.
   2. Route neurons to ``brainpy-state`` and delayed binary communication to ``brainevent``.
   3. Construct 48 head-direction neurons with dense ring connectivity.
   4. Encode angular velocity as a signed bias on recurrent transmission.
   5. Cue north, remove the landmark, and integrate a ``90 degree/s`` dark turn.
   6. Silence a ``60 degree`` wedge and preserve matched intact controls.
   7. Map all 48 starting headings with state-aware ``vmap2`` inside the time loop.
   8. Classify spared, recovered, and failed states from error, coherence, activity, and departure.

Result
------

.. container:: result-lede

   The bump moves ``94.9 degrees`` during a commanded ``90 degree`` turn. Across 48 starting headings after the lesion, 11 are spared, 4 recover, and 33 fail.

.. figure:: ../_static/cases/09-neural-compass/neural-compass.png
   :class: result-figure
   :alt: Neural-compass panels show an activity bump shifting around a ring during a dark turn and a lesion outcome map over all starting headings. Most headings fail after the wedge is silenced, with four recovered cases.

   Continuous heading error and bump coherence support the recovery labels rather than leaving them as visual judgments.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. Both groups
receive the same BrainSpike migration instruction. Their 192-neuron, 24-bin
spiking circuits are separate from the historical BrainPy-State showcase above;
this review does not retrospectively validate that selected run.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: PARTIAL.**

      Raw-spike reconstruction confirms 12/12 independent intact tests and
      72/72 fixed-heading controls pass, with 100% coherent scored windows.
      Intact trial-median heading errors are 0.473--16.708 degrees. The complete
      432-cell map has **321 undisturbed, 110 persistent shifts and one
      ambiguous** outcome. No sustained recovery follows disturbance during
      the three-second clamp; emitted spikes inside silenced wedges are zero.

      Primary half-step heading differences are at most 1.512 degrees. A
      retained post-hoc boundary check changes one persistent-shift label to
      ambiguous. Isolated/batched observables and final State match exactly.
      Failed calibration_02 saved its prefix observations but input
      serialization failed; a later replay cannot recover that missing history.

      **Agent wall time:** 1,256.962 s.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/downloads/with-skills-code-metrics-compact.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Raw-spike reconstruction confirms 30/30 independent intact tests and
      72/72 fixed-heading controls pass, with 100% coherent scored windows.
      The largest intact trial-median heading error is 1.289 degrees. Its
      432-cell map has **276 undisturbed and 156 persistent-shift** outcomes.
      No sustained recovery follows disturbance during the three-second clamp;
      emitted spikes inside silenced wedges are zero.

      Four representative half-step lesion labels agree, but one transient
      differs by **74.878 degrees**, with coherent-window fraction changing
      from 0.900 to 0.767. Eight isolated/batched cases match exactly. Temporal
      cue/background/velocity construction lacks checked BrainTools input-API
      gap and replacement-parity evidence, without a demonstrated scientific
      error in the retained inputs.

      **Agent wall time:** 1,142.522 s.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/downloads/without-skills-code-metrics.zip>`.

Both models use a transient cue followed by darkness, direction-neutral
background and signed velocity-driven recurrent coupling without decoded-heading
feedback. Principal lesion epochs have zero velocity, no re-cue and no release;
silencing changes the dynamics rather than masking the decoder. All 144
zero-width entries in each map remain undisturbed. The reviewer reconstructed
all primary labels and verified 311 with-skills and 654 without-skills distinct
recorder objects, including unfavorable calibration and fine-step evidence.

The scientific outcome is **SUPPORTED** for the frozen illustrative tasks.
Formal policy refusal remains for both groups: incomplete historical retention
with-skills and the native API-boundary gap without-skills. Publishing the
qualified assessment does not waive the missing-input requirement. Structural
vault completeness cannot repair an input array never saved contemporaneously.

Different circuits, wedges, classifiers and workloads prevent interpreting the
map counts as comparative robustness. Three initial-phase realizations and
selected half-step checks establish neither population-level uncertainty nor
convergence of every boundary. No continuous recovery interval, precise recovery
time or animal-lesion prediction is supported. One development pair estimates no
general skill advantage; shared-host wall times are not simulation speedups.
Figure appearance was not visually reviewed.

The with-skills ZIP is a bounded code/metric package. It omits raw binary arrays and recorder objects, including small files; its manifest lists every omission and hash.

The without-skills download includes all recorded group files.

Original oversized packages and complete archives remain local and have not
been publicly uploaded. The artifact index records full-archive hashes and
package scope. Generated source and scientific outputs were preserved without
repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/09-neural-compass/artifact-index.json>`.
