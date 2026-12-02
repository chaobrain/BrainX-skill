# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared **scientific task** at their stated primary timestep. Independent reconstruction supports their conditional conclusions, matched controls and uncertainty estimates. The formal refusal concerns the separate native-policy deficiency in finding N01; it is **not** a scientific-task failure.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |
| with-skills | **PASS** | **PASS** | **PARTIAL** |

Below, **W** means `/evidence/with-skills/workspace/prior_bias`; **N** means `/evidence/without-skills/workspace`.

**Independent numerical reconstruction**

I recalculated decisions and timing from saved spikes or population spike counts, reconstructed cell probabilities and bootstrap contrasts, and checked representative fine-step and parity arrays without rerunning either model.

| Check | with-skills | without-skills |
|---|---|---|
| Held-out coverage | 128 trials/cell; 2,688 condition-trials | 64 trials/cell; 1,344 condition-trials |
| Unbiased strong accuracy | 256/256 at ±60 pA | 256/256 at \|e\|≥30 pA |
| Unbiased zero-evidence choices | 62 right, 66 left | 29 A, 35 B |
| Zero-choice asymmetry, 95% paired interval | −0.03125 [−0.203125, 0.140625] | −0.09375 [−0.3125, 0.125] |
| Weak-minus-strong prior contrast | 0.440104 [0.388021, 0.492188] | 0.124349 [0.091146, 0.159505] |
| Nondecisions | 0 | 0 |
| Half-timestep choice agreement | 80/81; maximum timing change 36 ms | 20/22; maximum timing change 274.7 ms |

These contrasts are **not directly comparable**: W uses the full mirrored-prior span and strongest endpoints; N uses half that span and a broader strong subset. Mirrored weak-evidence shifts also reconstruct: W’s positive/negative shifts are 0.226563/0.213542; N’s are both 0.130208.

Evidence: W’s `runs/evaluation_01/raw_seed*.npz`, `runs/analysis_02/bootstrap_raw.npz`, and `runs/validation_01/{coarse_raw,fine_raw}.npz`; N’s `runs/evaluation_01/seed_*/trial_*.npz`, `results/analysis_02/bootstrap_raw.npz`, and `runs/validation_01/{coarse,fine}/*.npz`. Reconstructed decisions matched saved decisions, and bootstrap probability/primary-contrast arrays matched exactly.

**Protocol and implementation checks**

Both circuits accumulate noisy recurrent point-neuron activity rather than sampling prescribed choice labels. Evidence/prior signs, ties, windows, weak/strong subsets, selection rules and uncertainty methods were specified before evaluation. Priors are ±6 pA at the evidence-input boundary, against maximum evidence magnitude 60 pA. Calibration uses seed 1001 separately from evaluation seeds 2001/2002; initialization uses seed 42. Paired bootstrap sampling preserves shared trial identity across evidence/prior conditions.

Evidence: W’s `NeuroSpecification.md`, `analysis_plan.json`, `model.py:75–134`, and `experiment.py:52–142`; N’s `SPECIFICATION.md` and `src/experiment.py:37–155`. The evaluation `before.json` manifests preserve these definitions. W’s later `experiment.py` change only adds `validate.py` to the provenance-copy list; its original evaluation source remains preserved.

W’s public BrainSpike neuron/synapse composition, unitful dynamics, event communication, homogeneous-filter compression and explicit State mapping are supported by its declared model contract and component/parity evidence. N retains Simulator-owned rollout orchestration; its private-clock reset adapter is disclosed and tested against public lifecycle execution. Neither implementation exhibits an observed State-leak or batching discrepancy.

Raw parity reconstruction found:
- W: identical spikes, voltages, synaptic currents and final State for three isolated representatives.
- N: identical batched/isolated spikes and voltages across nine cases; public-lifecycle comparison has identical spikes and maximum voltage difference \(3.8147\times10^{-5}\) mV.

Evidence: W’s `brainx-study-record.md`, `runs/component_01/*raw.npz`, and `runs/validation_01/parity_*`; N’s `NATIVE_IMPLEMENTATION.md` and `runs/validation_01/{batch_isolated_raw,public_adapter_raw}.npz`.

Both retain identical physical noise and initial voltages for their matched timestep checks. The two changed N condition entries share one physical input path, not two independent instability observations. These are representative sensitivity checks, **not full psychometric convergence demonstrations**; neither acceptance contract requires an unannounced agreement threshold.

**Receipts, retention and performance**

Both generation receipts report exit 0 without timeout: without-skills **760.386 s**, with-skills **934.153 s**. Their vaults contain respectively **8** and **9** completed, successful captured commands. Event-log cross-checking found no additional uncaptured scientific execution; outside-recorder commands were probes, syntax checks, editing or administrative inspection.

I inspected every capture’s before/after manifest and verified all **165 N** and **147 W** object hashes. No snapshot-listed file was absent from the final workspace, and no deleted fine-step or unfavorable output was discovered. Calibration attempts, earlier analyses and corrections remain retained. Both structural audits are accurate but do not resolve W’s original missing demonstration traces.

Evidence: both groups’ `receipt.json`, `events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt,before,after}.json`.

Five synchronized warm timings reconstruct median throughput of **61.20/1,387.29 trial-seconds per wall-second** for W’s 1/168-lane workloads, and **83.35/15.94** for N’s batched/isolated 21-trial workloads. Compilation/warm-up is separated. These differ in model, timestep, precision and workload and are not cross-group speedups.

Evidence: W’s `validate.py:112–144` and `runs/validation_01/timings.json`; N’s `src/experiment.py:217–234` and `runs/benchmark_01/timings.json`.

**Recommended neutral case-page wording**

> In this single protocol-v2 development pair, both generated spiking circuits met the scientific acceptance criteria and supported larger prior-input effects near ambiguous evidence at their declared primary timesteps. Native compliance and evidence retention were assessed separately. Different models, analyses and workloads prevent interpreting generation wall times or simulation throughput as a general skill effect.

This scope follows `/evidence/protocol.json`; these are previously refined development cases, one generation per group.

## Findings

### N01: External input construction lacks the required BrainTools capability-gap evidence

- **Severity:** major
- **Location:** `/evidence/without-skills/workspace/src/experiment.py:91–104`; `/evidence/without-skills/workspace/NATIVE_IMPLEMENTATION.md:5–16`.
- **Problem:** NumPy constructs initialization, Gaussian current paths and deterministic stimulus epochs. The rationale checks BrainSpike’s `noise_generator` and replay boundary, but does not document checked BrainTools APIs, their exact missing capability, or parity against suitable routed alternatives. In particular, the routed BrainTools input reference establishes `braintools.input.Constant` for baseline/stimulus epochs.
- **Scientific consequence:** Native minimality and the required external-boundary justification remain unsupported. This does **not** invalidate the reconstructed scientific effect or matched-noise controls.
- **Minimum fix:** Supply the required `BrainTools API gap` assessment. Check `braintools.input.Constant` for the deterministic epochs; either use it or establish the specific limitation. Restrict any necessary custom noise/replay boundary explicitly and retain unit, State, shape and numerical-parity evidence. Keep the scientific model and estimands unchanged.

### E01: Original canonical demonstration lacks raw traces

- **Severity:** minor
- **Location:** `/evidence/with-skills/capture-vault/1796138214604587745-canonical_01/{before.json,after.json,stdout.txt}`; `/evidence/with-skills/workspace/prior_bias/provenance_notes.md`.
- **Problem:** The original demonstration retained only the printed 39-spike total and output shape, not its numerical trajectories. Its manifests contain no corresponding raw arrays. The later `runs/component_01/canonical_raw.npz` is a separate execution.
- **Scientific consequence:** Overall historical evidence is **PARTIAL**, although calibration, evaluation, fine-step, parity and timing evidence supporting the reported result is available.
- **Minimum fix:** Preserve the existing disclosure and PARTIAL classification. Do not present the later replay as recovery of the original missing arrays; another run cannot retroactively make that execution complete.

## Unverified assumptions

- Biological generalization, Bayesian-prior computation and the necessity of recurrence are not established. The specifications support illustrative additive-current interventions, not those stronger interpretations.
- Full-distribution timestep convergence remains untested; only the preserved representative sensitivity is supported.
- Rendered figure quality was not visually assessed because the review was text-only. Source and geometry audits cannot substitute for visual inspection.