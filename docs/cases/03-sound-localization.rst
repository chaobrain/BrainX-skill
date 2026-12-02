Sound localization
==================

This experiment uses only the submillisecond difference between left- and right-ear arrival times to drive a spiking direction readout. Exact delay taps, event communication, and batched independent state make timing semantics the core of the implementation.

Prompt
------

.. container:: prompt-bubble

   Build a spiking network that tells whether a sound came from the left or right using only the tiny difference in when it reaches the two ears.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the system as a point-neuron auditory circuit.
   2. Route neurons to ``brainpy-state``, spike delivery to ``brainevent``, and physical timing to ``brainunit``.
   3. Select the Jeffress delay-line principle with two auditory relays and a coincidence bank.
   4. Round physical interaural delays once to an explicit ``0.05 ms`` time grid.
   5. Deliver binary spikes through fixed-fan-out projections to left and right readouts.
   6. Give every interaural delay independent mapped membrane, refractory, and delay state.
   7. Advance all lanes through one state-aware ``vmap2`` step inside ``for_loop``.
   8. Verify delay impulse convention, dimensional bounds, and direction labels with three tests.

Result
------

.. container:: result-lede

   Every tested negative interaural time difference is classified as ``RIGHT``, every positive difference as ``LEFT``, and simultaneous arrival as ``CENTER``. All three focused tests pass.

.. raw:: html

   <div class="sound-evidence" role="img" aria-label="Direction classification evidence: negative interaural delays are right, zero is center, and positive delays are left.">
     <div><strong>−0.60 ms</strong><span>RIGHT</span></div>
     <div><strong>−0.20 ms</strong><span>RIGHT</span></div>
     <div><strong>0.00 ms</strong><span>CENTER</span></div>
     <div><strong>+0.20 ms</strong><span>LEFT</span></div>
     <div><strong>+0.60 ms</strong><span>LEFT</span></div>
   </div>

The selected run did not generate a plot. This structured result preserves the committed classification evidence without inventing a graph.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
scientific contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``.
Both groups receive the same BrainSpike migration instruction. This evaluation
is separate from the historical showcase above; each group chooses its own
circuit, delay grid and sign convention within the shared acceptance boundary.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Raw-spike review confirms **360/360** nonzero trials correct, all
      360 matched swaps exchanging direction, and 60 zero-delay abstentions.
      The 39 half-step representatives retain all predictions and readout
      counts. Maximum ordered spike displacement is 0.0125 ms; voltage
      trajectories are not identical. All eight off-grid stress cases fail
      direction classification by abstaining and remain disclosed.

      **Agent wall time:** 1,270.771 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/downloads/with-skills-code-metrics.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: COMPLETE.**

      Raw-spike review confirms **192/192** nonzero trials correct, including
      96 independent base stimuli and their exact swaps; all 24 zero-delay
      controls abstain. All 216 stimuli retain predictions and readout counts
      at half timestep, although detector spike counts change in 116 trials.
      Six near-zero/out-of-bank stress cases fail by abstaining and remain
      disclosed.

      **Agent wall time:** 869.153 s.

      :download:`Code, metrics and recorded evidence (ZIP)
      <../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/downloads/without-skills-code-metrics.zip>`.

The independent reviewer reconstructed decisions from raw spikes, checked
matched timing controls, delay delivery, State isolation and half-step data,
and verified recorder coverage and object hashes, including failed attempts.
The two implementations use different native workflows and workloads. One
pair on a previously refined case establishes no general skill advantage.
Three case pairs shared the host during generation; wall times are descriptive
and cannot be interpreted as simulation speedups. Visual quality was not
reviewed because this evaluation uses text and numerical evidence only.

The light downloads omit files larger than 8 MiB. In the without-skills group,
this includes the main and half-step raw NPZ arrays and their recorder objects;
these remain in complete local archives, with hashes in the artifact index.
The with-skills download includes all recorded group files. Complete archives
are local backups and have not been publicly uploaded.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/parallel-three-20261201/03-sound-localization/artifact-index.json>`.
