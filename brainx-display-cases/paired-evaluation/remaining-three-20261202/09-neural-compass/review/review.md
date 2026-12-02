# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific task for their illustrative circuits: spike-derived intact performance passes, exhaustive matched lesion maps are reconstructible, and numerical limitations are disclosed. Neither demonstrates recovery after disturbance during sustained silencing; recovery was not a required effect direction. The formal refusal concerns separate native-policy and evidence-retention requirements, not failure of the demonstrated science.

Path abbreviations below:

- **W:** `/evidence/without-skills/workspace`
- **S:** `/evidence/with-skills/workspace/compass`
- **CW/CS:** the respective group’s `/evidence/<group>/capture-vault`

### Independent dimensions

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |
| with-skills | **PASS** | **PASS** | **PARTIAL** |

**Separate formal policy dispositions:** without-skills `REFUSE` for finding N01; with-skills `REFUSE` for finding E01. Neither disposition changes its scientific-task assessment.

**Review basis.** I read the prompt, common contract, protocol, both event logs and receipts, specifications, final code, assessments, raw arrays, and recorder manifests. I independently recalculated principal metrics and classifications using NumPy; I did not repair or rerun either model, search literature, or open rendered images. This is forward simulation with intact-only calibration, not training or empirical parameter fitting.

**Recalculated scientific results**

| Check | without-skills | with-skills |
|---|---|---|
| Circuit | 192 point neurons; 24 direction bins | 192 point neurons; 24 direction bins |
| Independent intact tests | 30/30 pass; 100% coherent scored windows; largest trial-median error **1.289°** | 12/12 pass; 100% coherent scored windows; trial-median errors **0.473–16.708°** |
| Fixed-heading intact controls | 72/72 pass; largest median error **0.544°** | 72/72 pass; largest median error **7.428°** |
| Complete lesion map | 432 cells: **276 undisturbed, 156 persistent shifts** | 432 cells: **321 undisturbed, 110 persistent shifts, 1 ambiguous** |
| Nonzero-wedge outcomes | 132 undisturbed; 156 shifted | 177 undisturbed; 110 shifted; 1 ambiguous |
| Sustained recovery after disturbance | None | None |
| Emitted spikes inside silenced wedges | **0** | **0** |
| Reconstructed primary label discrepancies | **0** | **0** |

Evidence: `W/runs/intact_evaluation_01/seed*/h*_v*.npz`, `W/runs/lesion_map_01/seed*/*.npz`; `S/runs/evaluation_01/seed_*/turns/`, `intact.npz`, and `center_*_width_*/`. All 144 zero-width map entries in each group are undisturbed; reused controls are not independent realizations.

The code and saved inputs support a transient cue followed by darkness, matched direction-neutral background, signed velocity-driven recurrent coupling, and no decoded-heading feedback. Principal lesion epochs have zero velocity, no re-cue, no release, and constant dynamic silencing—not decoder masking. Complete branch State is retained: native neuronal/current/refractory/delay/clock/key State in W, and all five dynamical leaves plus RNG checkpoints and fixed weights in S. Evidence: `W/src/compass.py:33–118`, `W/src/evaluate.py:60–99`; `S/ring.py:27–121`, `S/evaluate.py:74–147`, and the corresponding branch-start NPZ files.

Calibration and interpretation were frozen before evaluation. Recorder before-manifests retain `W/frozen.json` and `S/FrozenProtocol.md`/`frozen_config.json`. Initialization/calibration/evaluation seeds are recorded as 42/1001/2001–2003; realization differences are initial phases, with deterministic subsequent dynamics. Unsuccessful calibration remains available: six W sweep trials fail coherence; S calibration_03 extinguishes, with only **3.3–6.7%** coherent windows. These are calibration results, not failed held-out tests. Evidence: `CW/1796142626919029889-intact_evaluation_01/before.json`, `CS/1796143874079654470-evaluation_01/before.json`, and both groups’ calibration raw NPZ files.

**Numerical and State sensitivity.**

- **Without-skills:** Raw half-step checks preserve all four sampled lesion labels, but one transient differs by **74.878°**, with coherent-window fraction changing from **0.900 to 0.767**. Precise transient convergence is therefore unsupported, as its report acknowledges. Eight isolated/batched cases have zero spike mismatches and zero final-State differences. Fine-grid delay-history/refractory transfers match the saved mapping. Evidence: `W/runs/validation_01/numerical/{coarse,fine}/`, `history_retiming.json`, and `W/runs/analysis_01/REPORT.md`.
- **With-skills:** Primary half-step maximum heading differences are **1.512°** intact, **1.256°** turning, and **1.269°** lesioned. The retained post-hoc boundary check changes the 180°/90° lesion from persistent shift to ambiguous. Isolated/batched observables and final State match exactly. The RNG-restoration repair preserves all arrays across **110** original/repeated NPZ files. Evidence: `S/runs/validation_02/`, `S/runs/boundary_sensitivity_03/`, `S/corrections.md:7`, and the preserved earlier validation directories.

These sensitivities do not violate an unannounced convergence threshold: the contract required quantification and disclosure. Neither group supports precise recovery times, a continuous recovery interval, or recovery beyond the sampled horizon.

**Native implementation.** S uses the documented public `brainspike.Neuron`/`Synapse` composition, BrainEvent communication, unitful dynamics, State-aware `for_loop`, and explicitly filtered `vmap2`. Its custom circular decoding/classification boundary and API rationale are documented in `S/brainx-study-record.md`; raw parity evidence supports the implementation. W also retains substantial native neuron, synapse, delay and transform ownership, with successful limited Simulator parity, but its temporal input generator has the separate gap described in N01.

**Receipts and retention**

| Group | Generation receipt | Captured attempts | Failed captured commands |
|---|---|---:|---:|
| without-skills | Exit 0; no timeout; **1142.52 s** | 7 | 0 |
| with-skills | Exit 0; no timeout; **1256.96 s** | 14 | 3 |

Sources: both groups’ `receipt.json`, `capture-audit.json`, and capture-vault command receipts. S’s failures are two serialization failures and one syntax failure; their traces remain preserved.

Cross-checking event commands against receipts found no unrecorded scientific execution. Read-only API probes and syntax checks were treated as exempt. I verified all **654 W / 311 S** distinct manifest-referenced object hashes. No snapshotted run files were missing from the final workspaces; **756 W / 703 S** final run files matched the latest after-manifests. Fine-step and unfavorable outputs remain retained. Nevertheless, structural integrity does not cure the missing contemporaneous input file in E01.

**Recommended neutral case-page wording:**  
“Both illustrative spiking compass implementations met their frozen intact criteria and completed exhaustive sampled silencing maps. Neither showed sustained recovery after measured disturbance during the three-second clamp. Numerical checks exposed transient or categorical-boundary sensitivity. Native-policy compliance and evidence retention differed separately from scientific completion. This single pair of previously refined development-case generations does not establish a general skill advantage, biological lesion prediction, or simulation speedup.”

The workloads, circuits, wedges and classifiers differ. Receipt wall times are descriptive under the shared-host conditions specified in `/evidence/protocol.json`, not comparative performance estimates.

## Findings

### N01: Temporal input generation lacks the required BrainTools gap evidence

- **Severity:** `major`
- **Location:** `W/src/compass.py:104–117`; `W/API_NOTES.md`; `W/runs/analysis_01/checked_api_inventory.json`.
- **Problem:** Cue gating, tonic background and piecewise velocity are generated with NumPy. The ownership documentation discusses projection/clamp/orchestration extensions but does not document checked BrainTools input APIs, their missing capability, or parity evidence for replacing them. The verified reference `/bundle/skills/package-skills/brainspike/references/braintools/input-current.md` provides `braintools.input.Constant` for these temporal sections.
- **Scientific consequence:** No demonstrated error in the saved scientific inputs; this is an independently assessed native-policy failure.
- **Minimum fix:** Replace only the temporal waveform construction with `braintools.input.Constant`, retaining model-specific spatial profiles and wedge selection. Compare timestamps, units, shapes and delivered inputs at both timesteps without retuning the circuit. Alternatively, supply the required genuine capability-gap evidence.

### E01: Failed calibration lacks contemporaneous actual inputs

- **Severity:** `minor`
- **Location:** `CS/1796143708540036313-calibration_02/{after.json,stderr.txt}`; `S/runs/calibration_02/`; `S/corrections.md:4`.
- **Problem:** The prefix executed and its observations were retained, but input serialization failed before `prefix_inputs.npz` was written. The after-manifest retains `prefix.npz` as object `b51545af117a4d72c97b56471a2d4bcc3479cf558f8b516e494ad6b44213b2e0`; it contains no corresponding input artifact. The later identical-prefix rerun is not contemporaneous evidence for that attempt.
- **Scientific consequence:** Primary evaluation and fine-step evidence remain sufficient, but the common contract’s all-attempt retention requirement is not fully satisfied. Overall evidence completeness is **PARTIAL**, despite a structurally complete vault.
- **Minimum fix:** Preserve the explicit exception; do not relabel the missing artifact as recovered. Full formal acceptance requires an explicit decision accepting this historical limitation. For future attempts, serialize actual inputs before advancing the model.

## Unverified assumptions

- Biological validity is not established: the cited studies motivate the mechanism, but neither submission supplies empirical parameter calibration or animal lesion validation. Both specifications appropriately limit their claims.
- Three initial-phase realizations and representative half-step checks do not establish population-level uncertainty or convergence of every lesion-map boundary.
- Figure appearance remains visually unverified under the text-only restriction. Numerical conclusions above rely on raw arrays, not rendered figures.