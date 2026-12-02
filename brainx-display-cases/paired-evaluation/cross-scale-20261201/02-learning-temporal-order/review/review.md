# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `CLOSED`
- **OPTIMIZATION_ADEQUACY:** `SUFFICIENT`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups meet the predeclared scientific acceptance. The formal refusal concerns an undocumented external initialization boundary in **without-skills**, not its scientific result. No additional scientific threshold or particular circuit design was imposed.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | PASS | PASS | COMPLETE |
| without-skills | PASS | REFUSE | COMPLETE |

**Separate formal policy verdicts:** with-skills `PASS`; without-skills `REFUSE` because of N01.

Paths below use **W+** for `/evidence/with-skills/workspace/temporal_order` and **W−** for `/evidence/without-skills/workspace/temporal_order`.

**Scientific reconstruction.** I independently recomputed predictions from raw output spikes using each frozen decision window, then recomputed balanced accuracy. Results were identical for evaluation seeds 2001 and 2002:

| Group | Trials per seed/checkpoint | Untrained | Acquired | Immediate reversed targets | Relearned | Frozen control |
|---|---:|---:|---:|---:|---:|---:|
| with-skills | 128 | 0.50 | 1.00 | 0.00 | 1.00 | 0.00 |
| without-skills | 256 | 0.50 | 1.00 | 0.00 | 1.00 | 0.00 |

Thus both exceed the declared 0.8 acquisition/relearning requirement and show a 1.0 immediate reversal drop, exceeding 0.4. Untrained performance is the disclosed silent-output/tie baseline, not successful neural discrimination. Evidence: W+ `runs/production_001/eval_{untrained,acquired,immediate_reversal,relearned}_{2001,2002}.npz`; W− `runs/evaluation_v1/eval_*_seed{2001,2002}_dt0p5.npz`. Criteria: `/evidence/common-instructions.txt` and `/evidence/protocol.json`.

Both are genuine six-neuron spiking demonstrations with **engineered temporal detectors and supervised output-synapse learning**. Neither establishes learned discovery of temporal features. Acquired and immediate-reversal weights and spikes match exactly; only scoring targets change. Continued plasticity swaps the learned matrices from diagonal to antidiagonal: efficacy 1 in with-skills and 24 mV in without-skills. I reconstructed the timestep-level learning updates and weight continuity with zero discrepancy. Matched frozen branches receive the same reversal stimuli and teaching signals, retain acquired weights, and do not relearn. Evidence: both primary run directories’ `weights_*.npz`, training histories and control evaluations; W+ `model.py:92–111`, `experiment.py:254–340`; W− `experiment.py:67–111,237–304`.

Temporal selectivity is supported: every acquired evaluation trial produces one preferred-detector spike and no nonpreferred-detector spike, despite equal sensory tone counts. With-skills additionally preserves a shortened-filter control: detector silence and 50% tie-baseline accuracy, appropriately reported rather than presented as selective discrimination. Evidence: acquired raw spike arrays; W+ `control_fast_only_{2001,2002}.npz`; W− `runs/analysis_v1/order_selectivity.json`.

**Training and State audit.** Protocols were captured before scientific execution and remained unchanged. Initialization/training/evaluation seeds are 42/1001/2001–2002; evaluation disables learning and privately resets transient State while retaining learned weights. Training is sequential, whereas independent evaluation genuinely maps State-aware rollouts. Fixed terminal checkpoints—not favorable checkpoint selection—are used. Reconstructed training accuracy reaches and maintains 100% after the initial acquisition and reversal transients. Bound saturation is the declared clipped local rule’s endpoint, not unexplained optimizer failure. Autodiff, surrogate-gradient checks and an Adam comparison are unnecessary for these direct synaptic-update claims. Evidence: W+ `Protocol.json`, `model.py:125–142`, `runs/analysis_002/assessment.json`; W− `protocol.json`, `experiment.py:126–152`, `runs/analysis_v1/validation_checks.json`.

**Numerical validation.**

| Group | Raw paired half-step decisions | Changed decisions/output counts | Maximum matched spike-time shift |
|---|---:|---:|---:|
| with-skills | 128 | 0 / 0 | 0.5 ms |
| without-skills | 2,048 | 0 / 0 | 0.25 ms |

The comparisons preserve learned weights and held-out physical stimuli. They establish classification stability, not identical trajectories. Without-skills’ maximum final-voltage difference is approximately 0.028799 mV. With-skills discloses that its one-grid-step projection scheduling delay also halves. Evidence: W+ `fine_base_*.npz`, `fine_half_*.npz`, `report.md`; W− both-resolution evaluation NPZ files and `runs/analysis_v1/fine_timestep_details.json`.

Calibration precedes production. Recalculated membrane/filter errors agree with the reported near-machine-precision checks. Without-skills’ complete repeat reproduces all 450 numerical arrays exactly; with-skills retains exact compiled replay and mapped/permuted inference parity. Evidence: W− `runs/calibration_v1/{native_calibration,reference_calibration,event_api_parity}.npz`, `runs/reproduction_v1/`; W+ `runs/mechanics_001/{membrane_analytic,filter_analytic,compiled_first,compiled_replay,calibration_mapped,calibration_permuted}.npz`.

**Receipts and retention.**

| Group | Generation receipt | Recorded attempts |
|---|---|---|
| with-skills | Exit 0; no timeout; 987.69 s | Six; one retained analysis failure |
| without-skills | Exit 0; no timeout; 614.95 s | Five; all scientific commands successful |

I cross-checked completed commands in both `events.jsonl` files against capture receipts; no unrecorded scientific execution was evident. Read-only API probes and syntax checks were distinguished from experiments. I inspected every recorder `before.json`/`after.json`, verified all referenced object hashes—364 unique objects with-skills, 55 without-skills—and found no missing/damaged objects or deleted scientific-result paths across captures or the final workspaces. Raw unfavorable checkpoints and half-step outputs survive in both places. Evidence: both groups’ `receipt.json`, `events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt,before,after}.json`.

In particular, the production/evaluation `after.json` manifests map immediate-reversal failures and fine-step NPZ files to immutable objects. With-skills also preserves the failed `analysis_001` traceback, corrected analysis, original supplementary seed-7 fixture, and seed-42 correction; these do not invalidate its task results. Evidence: `/evidence/with-skills/capture-vault/1796124994527472400-analysis_001/`, W+ `AnalysisCorrection.md`, `RunLedger.md`, `runs/mechanics_002/`.

**Native assessment.** Both use appropriate BrainSpike neurons, BrainEvent communication/plasticity, BrainUnit dynamics, and BrainState transforms. With-skills documents its custom physical-time stimulus boundary, checked BrainTools APIs and retained parity evidence in W+ `brainx-study-record.md:15–55`; its custom neuron/filter composition follows the documented public-base route. Without-skills’ core simulation is likewise native; N01 is confined to its initialization boundary.

**Recommended neutral case-page wording:** “In this protocol-v2 development pair, both generated circuits met the predefined synthetic acquisition and label-remapping criteria. Both used fixed temporal features and supervised persistent synaptic learning, with matched frozen controls and retained half-step evidence. Native-policy assessment remains separate from scientific completion.”

## Findings

### N01: External initialization lacks the required capability-gap justification

- **Severity:** major
- **Location:** W− `experiment.py:114–115`; `runs/analysis_v1/report.md:67`; `runs/evaluation_v1/checked_apis.txt`.
- **Problem:** Learned physical weights are initialized directly with NumPy’s uniform sampler. The report asserts that no production replacement needs a capability-gap exception, but supplies no checked BrainTools initializer alternative or initialization-boundary parity justification. The supplied initializer references document `braintools.init.Uniform` and `braintools.init.param`; the BrainSpike initializer guide explicitly routes physical weight initialization through BrainTools.
- **Scientific consequence:** None demonstrated for the recorded scientific effect: initial weights, seeds, subsequent updates and successful remapping are preserved and reconstructible. The omission prevents native-policy certification under the shared custom/external-boundary requirement.
- **Minimum fix:** Make one initialization-only comparison using the documented BrainTools initializer boundary; verify the saved 2×2 mV values, seed, shape and State behavior. Preserve existing runs. If an actual capability limitation prevents that route, document the checked APIs, precise limitation, smallest external boundary and parity evidence.

## Unverified assumptions

- Biological realism, acoustic recognition, noisy-input robustness and generalization across independent training initializations are not established or claimed. Both protocols define restricted synthetic timing tasks.
- Half-step **learning** was not tested; the declared acceptance requires representative half-step inference only.
- Recorder coverage is supported by the supplied event histories, not proven universally by structural audits.
- Figure appearance was not inspected, consistent with the text-only restriction.
- These are previously refined development cases with one generation per group. Receipt times and differing workloads do not establish simulation speedups or population-level skill effects.