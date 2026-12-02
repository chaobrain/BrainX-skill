# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `PARTIALLY_SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `SUFFICIENT`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific acceptance for an illustrative, potentially negative or inconclusive experiment. Neither establishes a replay-specific memory benefit. The formal refusal concerns the **without-skills native implementation policy**, not scientific-task completion.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Separate formal policy verdicts:** with-skills `PASS`; without-skills `REFUSE`.

Paths below use:
- **W:** `/evidence/with-skills/workspace`
- **N:** `/evidence/without-skills/workspace/sleep_replay`

### Scientific verification

I reviewed the common contract, protocol, both specifications, source, tests, reports, event logs, receipts and capture manifests. Review was text-only, with no evidence edits or model reruns.

**Acquisition and calibration.** Both groups’ retained spikes reconstruct held-out acquired recall of **22/24, 23/24 and 23/24**, versus **0/24** untrained for every realization. Thus each passes the required acquisition gate before branching.

- **With-skills:** reconstructing online plasticity from training spikes reproduces all 51 weight checkpoints with **zero error**. Calibration reached 23/24; initialization contained no route-specific weight assignment.  
  Evidence: `W/experiment.py:98–140,297–318`; `W/runs/05_learning_calibration/{training_inputs.npz,training_observables.npz}`.
- **Without-skills:** reconstructing delayed-pre/previous-post native STDP reproduces the acquired weights within **4.5×10⁻¹⁵ mV**; the retained float32 trajectory agrees to its rounding precision. Failed calibration v1 remains available; v2/v3 calibration reached 21/24 before held-out evaluation.  
  Evidence: `N/experiment.py:195–211`; `N/calibration_v3/training_raw.npz`; `N/CALIBRATION_LOG.md`; `N/EVALUATION_FREEZE.json`.

These are local spike-plasticity experiments, not scalar-loss minimization. Gradient-optimizer closure is therefore not applicable; learning adequacy follows from the stipulated acquisition criterion, raw weight changes and held-out comparison—not an imposed Adam/BPTT requirement.

**Reconstructed sleep and fresh recall results.** Seed order is 2001/2002/2003. All reported reverse counts are zero.

| Group | Branch | Forward replay counts | Route spikes | Fresh post-sleep successes, each /24 |
|---|---|---|---|---|
| with-skills | Intact | 0 / 0 / 0 | 1222 / 1368 / 1355 | 16 / 18 / 17 |
| with-skills | Suppressed | 0 / 0 / 0 | 927 / 916 / 921 | 21 / 20 / 22 |
| with-skills | Sham | 0 / 0 / 0 | 1222 / 1368 / 1355 | 16 / 18 / 17 |
| with-skills | Frozen plasticity | 3 / 1 / 0 | 1571 / 1538 / 1493 | 21 / 20 / 22 |
| without-skills | Intact | 1 / 1 / 1 | 114 / 78 / 66 | 1 / 19 / 18 |
| without-skills | Suppressed | 0 / 0 / 0 | 0 / 0 / 0 | 23 / 22 / 18 |
| without-skills | Sham | 1 / 1 / 1 | 114 / 78 / 66 | 1 / 19 / 18 |
| without-skills | Frozen plasticity | 1 / 1 / 1 | 114 / 78 / 66 | 23 / 22 / 18 |

Sources: `W/runs/06_evaluation/sleep_seed*.npz`, `W/runs/09_independent_post_recall/*fresh_post.npz`; `N/evaluation_v1/sleep_*/{intact,suppressed,sham,frozen}_sleep_raw.npz`, `N/independent_post_v1/post_*/raw.npz`.

Recounting contiguous orders and independently evaluating shuffle windows reproduces the saved null counts:

- With-skills intact replay is absent; its descriptive shuffle p-values are 1. Frozen forward events have descriptive p-values approximately 0.001 and 0.002 in the two nonzero realizations.
- Without-skills intact forward replay has descriptive p≈0.004 per realization. The three events occur at different physical times and contain the required exact order—not merely increasing activation slopes.

Unknown/coactive events were retained. With-skills intact unknown-token counts are 200/249/262; without-skills primary sleep has none. These different detectors and workloads should not be treated as matched performance measures.  
Evidence: `W/protocol.json:63–75`, `W/runs/06_evaluation/*_shuffle.npz`; `N/SPECIFICATION.md`, `N/evaluation_v1/sleep_*/metrics.json`; both implementations’ observation functions.

**Controls, inputs and State.**

- Full saved branch starts match their acquired checkpoint and one another, apart from the declared operational re-keying/control settings.
- Actual intact sleep external current and spike-input arrays are zero. With-skills declares retained State and intrinsic excitability/diffusion; without-skills declares native intrinsic escape-rate activity.
- With-skills attenuates inter-place transmission by 95%; without-skills hyperpolarizes all route cells. Neither deletes learned weights.
- Shams have recorded timing/targets/dose. They are not activity-matched controls capable of isolating replay mediation.
- Frozen-sleep weights remain acquired. Recall weights remain frozen, with transient neural/delay/trace State reset.

Evidence: `W/experiment.py:144–179,278–293,339–395`, `W/runs/06_evaluation/*initial_full_state.npz`, `W/analysis-plan.md`; `N/experiment.py:78–118,180–190,233–251`, `N/evaluation_v1/sleep_*/initial_full_state_all_branches.npz`, and saved recall reset-State files.

The suppression scope is reported honestly: with-skills has no intact replay to demonstrate successful replay suppression; without-skills suppresses **all** route activity. Neither supports replay-specific causation.

**Uncertainty and independent trials.** I reconstructed predictions/targets and frozen-weight checks for **1,008 with-skills** and **1,080 without-skills** retained recall trials, including calibration and fine-step evidence, without discrepancies. Both preserve their original reused-input comparison and add independently declared fresh post-test cohorts without changing model or detector.

Fresh intact-minus-suppressed recall differences reconstruct as:

- **With-skills:** −16.67 percentage points; paired 95% t interval **[−34.59, 1.26]**.
- **Without-skills:** −34.72 points; interval **[−158.21, 88.76]**.

The latter is an explicitly unbounded small-sample t approximation, not precise evidence of a large population effect.  
Evidence: `W/independent-recall-plan.md`, `W/runs/09_independent_post_recall/summary.json`; `N/INDEPENDENT_COHORT_FREEZE.json`, `N/independent_post_v1/summary.json`.

**Half-timestep evidence.** Both retain raw sleep/recall outputs and final weights from the same acquired weights with matched physical protocols.

- With-skills seed-2001 intact fresh recall changes **16/24 → 11/24**; frozen forward replay changes **3 → 0**. Intact final weights differ by up to approximately **0.426 nS**.
- Without-skills intact fresh recall changes **1/24 → 16/24**; forward count remains one, but activity changes **114 → 84 spikes**, with final-weight L1 difference approximately **32.189 mV**.

Both disclose that stochastic physical paths differ across timesteps and correctly avoid claiming training or numerical convergence. This satisfies the requested sensitivity check; it does not support a stable memory-benefit magnitude.  
Evidence: `W/runs/07_half_timestep/`, `W/runs/08_reconstruction/half_timestep_sensitivity.json`; `N/fine_step_v1/`, `N/analysis_v1/fine_step_sensitivity.csv`.

### Native implementation assessment

With-skills uses the documented public BrainSpike Neuron/Synapse composition, BrainEvent communication/plasticity, BrainUnit quantities and complete State-aware `vmap`/`for_loop`/`jit`. Its native-delay compatibility cast is bounded and supported by retained impulse, reset and singleton/mapped parity arrays. I verified exact spike/voltage/weight parity in those arrays.  
Evidence: `W/brainx-study-record.md`, `W/acceleration-and-parity.md`, `W/runs/04_mechanics/`.

Without-skills retains native BrainSpike dynamics and STDP rather than replacing their equations. Its learning gate has numerical parity, and retained sequential-versus-mapped sleep spikes, float32 voltages and final weights match exactly. Nevertheless, its generic current-waveform construction lacks the required owning-API gap evidence; finding **NATIVE-01** is independently refusal-level.

### Receipts and evidence retention

| Group | Generation receipt | Captured commands | Failed captured commands | Structural audit |
|---|---|---:|---:|---|
| with-skills | Exit 0; no timeout; 1302.6 s | 11 | 3 | Structurally complete |
| without-skills | Exit 0; no timeout; 959.8 s | 9 | 0 | Structurally complete |

Sources: each group’s `receipt.json`, `capture-audit.json` and `capture-vault/*/receipt.json`.

Cross-checking command events against receipts revealed no unrecorded scientific execution in the supplied logs; exempt probes and syntax checks were distinguished from experiments. All referenced snapshot objects were hash-verified: **230 with-skills and 186 without-skills**, with no damaged or missing objects. No captured path was absent from the final workspace; unfavorable calibration, failed mechanics and fine-step outputs remain retained.

The with-skills final workspace adds documented administrative updates after its last scientific capture and contains the disclosed incidental archived-import bytecode cache. Neither changes or removes manifested scientific arrays. The without-skills null permutations are reproducible from retained labels, source and seeds; their saved counts were independently regenerated—not assumed from the audit.  
Evidence: both `events.jsonl` files, both vaults’ `before.json`/`after.json` manifests and `objects/`; `W/report.md`; `N/evidence_audit_v1/`.

The reported times are descriptive generation times under shared-host contention, **not simulation speedups**.

**Recommended neutral case-page wording:**  
“Both implementations learned the route and completed the prespecified controlled comparison. One found no exact intact-sleep replay; the other found sparse forward replay. Neither established a replay-specific memory benefit, and both showed timestep sensitivity. Native implementation policy was assessed separately. This previously refined, non-held-out, single-generation development pair does not estimate a general skill effect.”

## Findings

### NATIVE-01: Custom current envelopes lack the required API-gap evidence

- **Severity:** `major`
- **Location:** `N/experiment.py:171–178,195–205,233–238`; `N/API_RECORD.md`.
- **Problem:** NumPy indexing constructs physical training, recall and intervention waveforms. The API record calls this host-side input generation but does not document checking suitable BrainTools input APIs, their missing capability, or replacement parity. The routed reference explicitly provides `braintools.input.Constant` for piecewise physical-current envelopes: `/bundle/skills/package-skills/brainspike/references/braintools/input-current.md`.
- **Scientific consequence:** No demonstrated scientific invalidity: actual currents, buffering, spikes and outcomes are retained and reconstructible. This is a separate native-policy failure.
- **Minimum fix:** Keep task-specific sampling/jitter at the host boundary, but use `braintools.input.Constant` for the envelopes; compare exact timing, current arrays and buffered delivery against the retained implementation. Alternatively, supply the required checked-API gap artifact and parity evidence if a genuine limitation prevents that substitution. No joint model or optimizer change is indicated.

## Unverified assumptions

- Both circuits are phenomenological, not experimentally validated biological sleep-memory models; their specifications explicitly limit interpretation accordingly (`W/NeuroSpecification.md`; `N/SPECIFICATION.md`).
- Three realizations from one acquired checkpoint do not establish across-training or biological-population generalization. Both reports disclose this limitation.
- The half-step checks cannot separate stochastic-path variation from deterministic discretization error or establish training convergence. The retained evidence supports sensitivity reporting only.