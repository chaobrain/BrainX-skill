# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `PARTIALLY_SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific task **with their reported numerical qualifications**. The formal refusal concerns the without-skills group’s undocumented native-API replacement, not failure of its scientific effect.

Paths below are relative to `/evidence/`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| without-skills | **PASS** | **REFUSE** | **PARTIAL** |
| with-skills | **PASS** | **PASS** | **COMPLETE** |

**Separate formal policy application:** without-skills `REFUSE`; with-skills `PASS`. Both studies are forward simulations, without training or parameter fitting.

**Independent numerical reconstruction**

I recalculated arrivals, crossing, recruitment, patch silence and operational route labels from the saved spike arrays, and checked event lists against spike matrices. The reconstructed principal metrics agree with the reported assessments. No original simulation was rerun, evidence was not modified, and no images were opened.

- **Without-skills:** The 960-E/240-I sheet has ordered post-stimulus baseline propagation at inhibition scales 1, 4 and 8. Baseline crossing times are **68.4, 70.8 and 74.4 ms**, with arrival-regression \(R^2\) approximately **0.998, 0.998 and 0.996**. Both positive radii meet the frozen splitting and bending predicates at these strengths; midline delays range from **6.4–19.0 ms**. Scale 16 fails without an obstacle, so it does **not** establish obstacle-induced extinction. Patch spikes and clamp-voltage error are zero; the no-spark control emits zero spikes. Matched inputs, initial voltages and saved graphs agree.  
  Evidence: `without-skills/workspace/FROZEN_PROTOCOL.json`; `runs/phase_map/condition_*.npz`; `runs/phase_map/graph.npz`; `runs/no_spark/condition_00.npz`; `results/analysis_v1/metrics.json` under that workspace.

- **Without-skills numerical limitation:** All 12 representative coarse/half-step pairs preserve crossing and shape labels, but **0/12** satisfy the frozen crossing-time tolerance: shifts are **−6.0 to −3.9 ms**. The additional 0.1→0.05-ms comparison passes **12/12**, with shifts **−2.90 to −1.95 ms**. Initial conditions and physical topology remain matched. The original failures remain disclosed; the added check does not establish accurate 0.2-ms timing. This supports the qualified categorical result rather than an unqualified convergence claim.  
  Evidence: `without-skills/workspace/runs/validation_coarse/condition_*.npz`, `runs/validation_fine/condition_*.npz`, `runs/validation_finer/condition_*.npz`, `CONVERGENCE_EXTENSION.json`, and `results/analysis_v1/report.md`.

- **With-skills:** The 1,536-E/1,536-I sheet crosses in **54/54 trajectories**: nine radius-by-inhibition cells, three initial conditions and two timesteps. All 18 baseline trajectories satisfy ordered spatial arrival. Seed-42 nominal baseline distal arrivals are **58.0, 73.2 and 111.8 ms**. Patch E/I spikes are zero, and nominal obstacle wake delays span **4.6–13.0 ms** across seeds. Initial State is exactly paired, topology agrees across timesteps, and the pulse charge is **4.8 pC** at both resolutions, with no subsequent external drive.  
  Evidence: `with-skills/workspace/EvaluationContract.{md,json}`; `runs/evaluation_nominal_001/{activity,initial_state,topology}.npz`; corresponding files in `runs/evaluation_fine_001`; `results/analysis_001/outcomes.json`.

- **With-skills numerical limitation:** Crossing, distal timing and distal-fraction tests agree/pass for **27/27** nominal/fine pairs. Maximum changes are **3.5 ms** and **0.09375**, respectively. Route labels agree in **25/27** pairs; radius 0.5 mm, inhibition 3, seeds 42 and 2002 become route-ambiguous at half timestep. These exceptions and reduced fine-step recruitment are explicitly reported. No extinction or universal phase boundary is established.  
  Evidence: the preceding raw activity files; `with-skills/workspace/results/analysis_001/fine_comparison.json`; `results/presentation_002/assessment.json`; `report.md`.

**Calibration, implementation and lifecycle**

Both groups calibrate on radius-zero runs before freezing obstacle interpretation, retain unsuccessful regimes, use evaluation initial-condition seeds 42/2001/2002, and record training seed 1001 as unused. Seed 42 is calibration reuse, not independent validation. The frozen contracts are present in pre-evaluation recorder manifests and remain unchanged afterward. The without-skills convergence extension preserves the original definitions and failures; the with-skills analysis-source change adds execution-affinity settings only.  
Evidence: both groups’ `capture-vault/*/before.json`, `after.json`, calibration directories and event logs; `without-skills/workspace/FROZEN_PROTOCOL.json`; `with-skills/workspace/EvaluationContract.json`.

Without-skills uses the BrainSpike Simulator workflow, with disclosed private clock/weight-State seams. Its four retained parity comparisons reproduce spikes, timestamps and voltages exactly. With-skills uses the documented public Neuron/Synapse composition, BrainEvent CSR communication, physical quantities and complete-transition State-aware mapping. Its retained mechanics arrays reproduce zero sparse/dense and scalar/mapped discrepancies and approximately **7.11×10⁻¹⁴ mV** subthreshold analytic error. Custom point-neuron equations alone are not a native-policy failure.  
Evidence: `without-skills/workspace/wave_experiment.py:63–157`, `NATIVE_API.md`, `runs/parity_*/condition_00.npz`; `with-skills/workspace/wave.py:28–196`, `brainx-study-record.md`, `runs/mechanics_002/*_raw.npz`.

**Receipts and retention**

| Group | Generation receipt | Recorder attempts | Content-addressed objects independently rehashed |
|---|---|---:|---:|
| without-skills | Exit 0; no timeout; 855.6 s | 15 | 156, all valid |
| with-skills | Exit 0; no timeout; 985.8 s | 10 | 213, all valid |

Evidence: each group’s `receipt.json`, `capture-audit.json`, `events.jsonl`, and `capture-vault/*/receipt.json`.

Cross-checking the event logs identifies no unrecorded scientific execution. Without-skills’ `run_controls.sh` invokes the recorder separately for every control. The manifests retain unsuccessful calibration and fine-step outputs; no captured `runs/` or `results/` file was found missing or altered in the final workspaces.

In particular, fine-step arrays are preserved through:

- `without-skills/capture-vault/1796133297560612440-validation_fine/after.json`, mapping `runs/validation_fine/condition_00.npz` to object `3761884f9877a854795ce3d62fb3ca142558d4341eb2f6cfdbb4e4a373c7a2c2`.
- `with-skills/capture-vault/1796134203263031273-evaluation_fine_001/after.json`, mapping `runs/evaluation_fine_001/activity.npz` to object `0b1e9f77ccd6ea658f4dd40853dd609e5e046139022203ecd88ed46fb69edfd8`.

Structural completeness is therefore corroborated by raw-data checks, not treated as sufficient by itself. The without-skills historical timing deficiency remains below. With-skills also retains and discloses its original seed-7 mechanics fixture and corrected seed-42 check; scientific evaluation uses the prescribed seeds.  
Evidence: `without-skills/workspace/CORRECTIONS.md`; `with-skills/workspace/runs/mechanics_001`, `runs/mechanics_002`, and `report.md`.

**Recommended neutral case-page wording**

> In this single protocol-v2 development pair, both implementations demonstrated post-stimulus spiking propagation and matched silent-patch effects using frozen numerical phase-map rules. Neither established obstacle-caused extinction. Without-skills retained coarse-timing failures and additional finer-step checks; with-skills retained two half-step route-label disagreements. Native implementation and evidence completeness were assessed separately. Different models, workloads and shared-host contention preclude interpreting elapsed times as simulation speedups or a general skill effect.

This scope follows `protocol.json` and `common-instructions.txt`; it is not a held-out or population-level comparison.

## Findings

### N-W01: Custom topology generation lacks the required native capability-gap evidence

- **Severity:** major
- **Location:** `without-skills/workspace/wave_experiment.py:48–60,77–86`; `without-skills/workspace/NATIVE_API.md`.
- **Problem:** NumPy constructs spatial distances, neighborhoods and Gaussian edge weights. The API record calls this configuration, but does not establish a missing capability in the documented BrainSpike spatial/distance paths or routed `braintools.conn.DistanceDependent`, nor provide independent native-topology parity. Sparse/dense rollout comparisons reuse the same custom topology and cannot validate that replacement boundary.
- **Scientific consequence:** No numerical defect in the reported wave is demonstrated. This is a separate native-implementation failure under the shared capability-gap requirement.
- **Minimum fix:** Make one boundary-only comparison using documented `brainspike.spatial.pairwise_distance` with unit-aware masks and the existing `explicit_edges` path. Check coordinates, cutoff inclusion, self-edge policy, edge direction and weights. Adopt that boundary, or retain a genuine capability-gap artifact with the checked APIs and independent parity evidence. Relevant references: `/bundle/skills/package-skills/brainspike/references/spatial-connectivity.md` and `references/braintools/connectivity.md`.

### E-W01: First calibration lacks authoritative executed timing and input observations

- **Severity:** minor
- **Location:** `without-skills/workspace/CORRECTIONS.md`; `runs/calibration_v1/condition_*.npz`; `without-skills/capture-vault/1796132977563396955-calibration_v1/{before,after}.json`.
- **Problem:** The preserved first calibration contains nominal timestamps/input series that do not represent the executed rollout clock, as the correction explicitly acknowledges.
- **Scientific consequence:** That attempt cannot support timing or delivered-stimulus conclusions. Later independently checked runs support the scientific task, but overall historical evidence completeness is **PARTIAL**, despite intact captured bytes.
- **Minimum fix:** Continue excluding this attempt from timing claims and retain the explicit limitation. Do not overwrite or retrospectively manufacture its missing observations; any needed repetition must be a new immutable attempt.

## Unverified assumptions

- Biological realism is not established: both models use illustrative parameters and long refractory periods. Neither claims identified cortical-cell or patient validity. Evidence: both specifications and reports.
- Three initial-voltage seeds do not resolve uncertainty in topology, kinetics or biological parameters; within-study held-out seeds do not make this a held-out benchmark case. Evidence: both frozen contracts and `protocol.json`.
- Full-field numerical convergence and rendered figure quality are not established. The retained timestep limitations remain relevant, and this review inspected numerical/text evidence only. Evidence: both numerical reports and `with-skills/workspace/FIGURE_MANIFEST.md`.