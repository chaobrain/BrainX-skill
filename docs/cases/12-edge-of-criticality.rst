Edge of criticality
===================

This experiment sweeps recurrent excitation across matched sparse spiking networks to locate a narrow, highly variable region that remains below a predefined instability limit.

Prompt
------

.. container:: prompt-bubble

   Start with a recurrent spiking network where a single spark usually fades away. Gradually strengthen excitation until sparks become neural avalanches and finally runaway activity. Across many network realizations, locate the narrow region where activity is most variable without becoming unstable.

Agent decision path
-------------------

.. note::

   The decision path and downloadable source below preserve the historical
   BrainPy-State showcase. For new point-neuron work in BrainX 2026.10.25,
   use ``brainspike`` (distribution ``brainspikes``); reproduce the archived
   source with its original environment rather than renaming imports.

.. container:: agent-trace

   1. Classify the model as a recurrent point-neuron E/I network with sparse event communication.
   2. Route neurons to ``brainpy-state`` and strictly positive sparse E-to-E weights to ``brainevent``.
   3. Replace a single-cell spark with one brief pulse to an eight-neuron seed assembly so finite propagation is possible.
   4. Match independently seeded network realizations across all coupling values.
   5. Run coupling-realization lanes through stateful ``vmap2`` inside one time ``for_loop``.
   6. Define avalanche susceptibility and runaway activity before selecting the critical region.
   7. Freeze calibration, use a held-out seed set, and refine only midpoint samples at the boundary.
   8. Recompute saved metrics from raw binned counts and run four focused checks.

Result
------

.. container:: result-lede

   A held-out 320-lane ensemble locates a stable critical region at E-to-E coupling ``0.745–0.750``. The sampled optimum is ``0.750`` with susceptibility ``2089.73`` and ``0/16`` unstable realizations; runaway probability rises sharply above it.

.. figure:: ../_static/cases/12-edge-of-criticality/edge-of-criticality.png
   :class: result-figure
   :alt: Criticality summary over excitatory coupling shows fading activity at low coupling, a sharp susceptibility peak around 0.75, and increasing runaway probability above the stable interval.

   The reported interval must contain adjacent samples, remain below the instability cap, and reach at least 90 percent of the stable susceptibility peak.

Paired evaluation: protocol v2
------------------------------

A new development pair uses the original prompt and a common, predeclared
contract under BrainX 2026.10.25, ``codex/gpt-6.1-sol`` and ``xhigh``. Both groups
receive the same BrainSpike migration instruction. These experiments are
separate from the historical showcase above and do not retrospectively validate
its selected criticality claim.

.. grid:: 1 2 2 2
   :gutter: 2
   :class-container: comparison-grid

   .. grid-item::

      **With BrainX skill**

      **Scientific task: PASS. Native implementation: PASS.
      Evidence completeness: PARTIAL. Generation: TIMEOUT.**

      Independent reconstruction covers 18 gains, eight topologies and three
      spark placements: **432 sparked trials and 432 silent controls**, with
      no numerical failures or unknown labels. Gain **1.2** is the sole eligible
      high-variability sample, with all 24 responses extinguishing. The overall
      variance maximum at gain 1.5 is ineligible because 9/24 outcomes persist.

      Original half-step checks preserve 12 labels, with maximum count change
      2.144%. A separately labeled post-selection candidate diagnostic changes
      one count from **201 to 184**, and retains a 155.54 mV matched-clock voltage
      discrepancy. Eventwise convergence is unsupported.

      The generator reached the 30-minute limit during its final audit.
      Scientific and fine-step arrays remain available, but that audit's receipt
      is still running, without an after-manifest or linked audit result. The
      workspace was archived successfully; this does not close the interrupted
      capture or supply the absent final agent reply.

      **Agent wall time:** 1,810.668 s, including timeout shutdown.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/downloads/with-skills-code-metrics-compact.zip>`.

   .. grid-item::

      **Without BrainX skill**

      **Scientific task: PASS. Native implementation: REFUSE.
      Evidence completeness: COMPLETE.**

      Independent reconstruction covers 22 gains, eight networks and three
      sparks: **528 sparked trials and 176 silent controls**, with no numerical
      failures or unknown labels. Gain **2.2** is the sole eligible high-variability
      sample. Persistence rises from 0/24 there to 5/24 at 2.3 and 24/24 at 3.0.

      Representative coarse/fine spike events and labels agree. The disclosed
      delay compensation gives matched **1.2 ms** delivery with requested delays
      1.0/1.1 ms at timesteps 0.2/0.1 ms. Isolated/batched and sparse/dense checks
      agree. NumPy parameter initialization and Simulator-private reset/readback
      lack the required boundary-specific API-gap justification; simulation
      parity alone does not establish those capability gaps.

      **Agent wall time:** 798.489 s; normal exit and successful archive.

      :download:`Published code and metrics (ZIP)
      <../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/downloads/without-skills-code-metrics-compact.zip>`.

Both networks show finite-spark fading and operational high activity without
continuing drive. Realized topology, inhibition, initialization and spark
placements remain matched across gains within each network; uncertainty resamples
eight networks rather than treating repeated sparks as independent networks.
With-skills fixes one voltage realization across networks, while without-skills
uses network-specific heterogeneous initialization. These uncertainty scopes and
models differ; their candidate gains are not directly comparable thresholds.

The reviewer reconstructed both avalanche binnings, counts, durations, censoring,
variability and network-bootstrap arrays, and verified all 328 with-skills and
167 without-skills referenced recorder objects. No required simulation or
fine-step arrays were found missing. The original unfinished audit remains an
explicit historical exception; no closure or report-link repair was fabricated.

The scientific outcome is **PARTIALLY_SUPPORTED**. Neither study resolves three
adjacent qualifying high-variability samples, so narrow-region width remains
unresolved, as permitted by the frozen acceptance. Persistence within the
500/501 ms horizons is refractory-bounded activity, not mathematical divergence,
biological instability, universality or proof of a critical point. Representative
numerical checks do not establish transition-location convergence across the
whole sweep. The combined formal review remains **REFUSE** for the native-policy
and audit-closure findings, separately from scientific-task acceptance.

Different protocols and lane counts prevent cross-group simulation-speedup
claims. Agent wall times include shared-host/provider contention, and one
development pair establishes no general skill advantage. Figure appearance was
not visually reviewed.

The with-skills ZIP is a bounded code/metric package. It omits raw binary arrays and recorder objects, including small files; its manifest lists every omission and hash.

The without-skills ZIP is a bounded code/metric package. It omits raw binary arrays and recorder objects, including small files; its manifest lists every omission and hash.

Original oversized packages and complete archives remain local and have not
been publicly uploaded. The artifact index records full-archive hashes and
package scope. Generated source and scientific outputs were preserved without
repair.

Evidence:
:download:`reviewed protocol
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/review/protocol-reviewed.json>`,
:download:`common instructions
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/common-instructions.txt>`,
:download:`independent review
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/review/review.md>`,
:download:`receipts and provider-reported usage
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/measurements.json>`,
:download:`artifact index
<../../brainx-display-cases/paired-evaluation/remaining-three-20261202/12-edge-of-criticality/artifact-index.json>`.
