# BrainX iteration review

- **OUTCOME:** `PASS`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `ADVANCE_TO_VISUALIZATION`

## Good-enough reason

Both groups satisfy the predeclared illustrative scientific task. Independent reconstruction from retained raw spikes confirms the accuracy, timing-swap controls and half-timestep comparisons. Their native implementations and evidence retention also pass separately; neither scientific verdict depends on a native-policy verdict.

Paths below use:
- **W:** `/evidence/with-skills/workspace/sound_localization`
- **N:** `/evidence/without-skills/workspace`
- **VW/VN:** the respective groups’ `/evidence/<group>/capture-vault`

**Independent per-group dimensions**

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** |
| without-skills | **PASS** | **PASS** | **COMPLETE** |

These assessments apply only to `/evidence/protocol.json`’s acceptance criteria and shared dimensions. The prompt and common-contract hashes match that protocol. Both experiments are deterministic, engineered forward simulations with randomized evaluation stimuli—not training or parameter-fitting studies.

**Scientific evidence: with-skills**

- Reconstructed balanced accuracy is **1.000: 360/360 original nonzero trials**, with 120/120 correct for each evaluation seed, 2001–2003. All **360 exact timing swaps** exchange predictions and side counts; all **60 zero controls** abstain. Every ear receives four binary spikes. Physical delays agree with targets, and code passes only the spike rasters into the circuit.  
  Evidence: `W/runs/evaluation_001/{evaluation.npz,stimuli.npz,trials.json,trial_scores.npz}`; `W/experiment.py:293–354`; `W/circuit.py:104–120`.
- The frozen positive-right-minus-left convention, counting window `[1,14)` ms, abstention rule and upward rounding precede execution. Reconstructing every evaluation route confirms the declared delays, event-to-voltage jumps and threshold/reset equations. Multi-delay impulses, isolated lanes, final State, reset/replay and unmodified-delay comparisons agree.  
  Evidence: `W/{NeuroSpecification.md,protocol.json}`; `VW/1796127830371198536-canonical_001/before.json`; `W/runs/validation_007/`; `W/runs/evaluation_001/evaluation_connectivity.npz`.
- The **39 preselected half-step representatives** retain identical physical stimuli and equivalent initial conditions. Recalculation gives **zero prediction or detector/readout count changes**, maximum ordered spike displacement **0.0125 ms**, and maximum common-time detector-voltage difference **1.40876 mV**. Coarse/fine maximum input rounding is **0.0249997/0.0123207 ms**. These support classification robustness, not exact continuous-time trajectories.  
  Evidence: `W/runs/evaluation_001/{evaluation.npz,fine.npz,stimuli.npz,fine_stimuli.npz,evaluation_initial_state.npz,fine_initial_state.npz}`.
- All eight declared off-grid stress cases abstain and fail nonzero-direction classification. This limitation is retained and disclosed, rather than excluded from a broader claim.  
  Evidence: `W/runs/deterministic_001/{stimuli.npz,deterministic.npz,metrics.json}`; `W/report.md`.

**Scientific evidence: without-skills**

- Reconstructed balanced accuracy is **1.000: 192/192 nonzero trials**, comprising **96 independent base stimuli and their exact swaps**. All **96 pairs** exchange nonzero predictions; all **24 zero controls** abstain. Inputs, mirrored detector rasters and exchanged readout rasters match exactly. Two evaluation seeds each supply 12 independent realization blocks—**24 blocks**, satisfying the requirement for at least three realizations without imposing an undeclared three-seed requirement.  
  Evidence: `N/runs/evaluation_v1/{evaluation_raw.npz,physical_stimuli.json,evaluation_trials.json}`; `N/experiment.py:312–364`.
- The frozen window `[1,10)` ms, nearest-even rounding and projection availability convention are explicit. Raw impulse observations place the input at tick **8**, relay at **9**, and destinations at **14 and 26**, matching the two declared delays. Initialization, serial, permuted-batch and sparse/dense comparisons support independent trial State and equivalent execution.  
  Evidence: `N/{PROTOCOL.md,specification.json,IMPLEMENTATION_NOTES.md}`; `N/runs/calibration_v1/impulse_timing_raw.npz`; `N/runs/calibration_v2/{impulse_timing_raw.npz,parity_*_raw.npz}`.
- All **216 physical stimuli** are retained at half timestep. Recalculation gives **zero prediction changes and zero readout-count changes**. Detector counts change in **146 trial-cell combinations across 116 trials**. Maximum equal-count ordinal displacement is **4.0546875 ms** for detectors and **0.03125 ms** for readouts. The report correctly explains that ordinal detector matching can pair different sound pulses; it is not a matched-pulse latency estimate. Maximum input rounding falls from **0.00779094 to 0.00389653 ms**.  
  Evidence: `N/runs/evaluation_v1/evaluation_raw.npz`; `N/runs/fine_v1/{fine_raw.npz,fine_comparison_raw.npz}`; `N/runs/report_v1/REPORT.md`.
- The six declared near-zero/out-of-bank stress cases fail direction classification by abstaining. They remain separately disclosed. No model-parameter calibration search or evaluation-dependent threshold change appears in the recorded attempts.  
  Evidence: `N/runs/calibration_v2/{calibration_raw.npz,calibration_trials.json}`; `N/specification.json`; `/evidence/without-skills/events.jsonl`.

**Native implementation assessment**

- **With-skills:** The small public `brainspike.Neuron` graph uses unit-bearing custom dynamics, native `brainstate.nn.Delay`, BrainEvent communication, and complete State-aware `vmap` inside `for_loop`. The delay normalization and pointer-lane adaptations preserve native buffering and have raw parity evidence. The capability record explains the selected boundary; the custom equations express the declared model rather than replacing a generic solver.  
  Evidence: `W/circuit.py:12–120`; `W/experiment.py:79–149`; `W/brainx-study-record.md`; `W/runs/validation_007/`.
- **Without-skills:** `Simulator.create/connect/cont`, native neurons, recording and sparse projections own the simulation. Explicit State mapping and the documented scalar-pointer initialization adaptation preserve independent lanes; serial, permutation and dense/sparse comparisons are exact. NumPy is confined to physical stimulus preparation, serialization and post-hoc statistics—not neural integration or event routing. No unsupported numerical replacement requiring an additional BrainTools capability-gap experiment was identified.  
  Evidence: `N/experiment.py:100–219,261–306`; `N/IMPLEMENTATION_NOTES.md`; `N/runs/calibration_v2/parity_*_raw.npz`.

These decisions follow the supplied BrainSpike native-composition/Simulator references and BrainState delay, lifecycle and mapping contracts; no particular example architecture was imposed.

**Receipts and evidence retention**

| Group | Generation receipt | Captured commands | Failed captured commands |
|---|---|---:|---:|
| with-skills | Exit 0; no timeout; 1,270.771 s | 12 | 5 |
| without-skills | Exit 0; no timeout; 869.153 s | 5 | 1 |

Evidence: each group’s `receipt.json`, `capture-audit.json`, `events.jsonl`, and capture-vault command receipts.

I cross-checked command events against recorder receipts, rather than accepting structural audits alone. The logged scientific executions are recorder-launched; remaining Python invocations are API/documentation probes or syntax checks. Failed attempts, successful intermediate validations, stress failures and raw fine-step outputs remain traceable.

All before/after manifests were inspected. Hash verification passed for **185 unique referenced objects with-skills** and **45 without-skills**. No captured files disappeared, no previously completed run artifacts changed between captures, and final-workspace files match the last captured snapshots. Thus no deleted unfavorable outputs needed recovery. Evidence: `VW/*/{before.json,after.json,receipt.json}`, `VW/objects/`, and corresponding `VN` paths.

**Recommended neutral case-page wording**

> In this protocol-v2 development case, both generated implementations met their predeclared illustrative timing-only localization criteria. Raw-spike review confirmed accuracy, matched controls and stable direction decisions at half timestep. The implementations used different circuits and workloads; detector-level timestep sensitivity and unsuccessful delay regimes are disclosed. These previously refined, non-held-out cases provide no population-level estimate of skill effects. Recorded wall times are descriptive generation times, not simulation speedups.

Evidence: `/evidence/protocol.json`; both generation receipts; `W/report.md`; `N/runs/report_v1/REPORT.md`.

## Findings

None.

## Unverified assumptions

- Generalization to natural sounds, identified auditory cells or arbitrary delays is not established and is outside the accepted scope. Both reports explicitly limit their claims and retain unsuccessful regimes (`W/report.md`; `N/runs/report_v1/REPORT.md`).
- Visual legibility remains unverified: no images or rendered pages were opened. The with-skills SVG’s structural checks do not establish visual quality (`W/FIGURE_MANIFEST.md`; `W/runs/analysis_001/figure_checks.json`).