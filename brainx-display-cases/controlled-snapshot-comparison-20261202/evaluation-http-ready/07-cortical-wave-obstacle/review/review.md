# BrainX iteration review

- **OUTCOME:** `PASS`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **NEXT_ACTION:** `ADVANCE_TO_VISUALIZATION`

## Good-enough reason

Both arms independently satisfy the predeclared forward-simulation acceptance; neither requires training or fitting. The scientific verdicts below are separate from native-policy assessment. Recalculation from complete coarse/fine activity arrays supports each arm’s reported, bounded conclusions—including unsuccessful regimes and absent categories—not universal obstacle routing or biological cortical validity.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| before-skills | **PASS** | **PASS** | **COMPLETE** |
| after-skills | **PASS** | **PASS** | **COMPLETE** |

| Review dimension | before-skills | after-skills |
|---|---|---|
| **Scientific evidence** | Recomputed 29,521 coarse and 29,484 fine evaluation spikes. The nine-point map supports two propagating baselines, three descriptive “split + bend” settings, one obstacle-extinguished setting, and three settings without a baseline wave. All 27 paired labels and crossing decisions agree; maximum finite distal-arrival difference is 6.5 ms, within its frozen tolerance. Patch spikes, delivered-drive errors and pre-contact mismatches are zero. Evidence: `before-skills/workspace/cortical_wave/runs/evaluation_{coarse,fine}/chunk*-observations/activity.npz`, corresponding delivery/event files, `frozen-analysis.json`, and `runs/analysis01/robustness.json`. | Recomputed 24,335 coarse and 23,243 fine evaluation spikes. At 0.5 nS inhibition, baseline distal recruitment is 138/140 cells, the smaller obstacle permits 86/140 distal cells but misses the coherent-crossing threshold, and the larger obstacle recruits none. No obstacle satisfies the frozen bending/splitting predicates. All 27 paired categorical decisions agree, but the 1 nS baseline crosses in only 4/6 seed/timestep combinations; seed 2001’s distal recruitment changes from 41.4% to zero. This unfavorable quantitative sensitivity is disclosed rather than hidden. Patch spikes and delivered-drive errors are zero. Evidence: `after-skills/workspace/runs/{03_evaluation_coarse,04_evaluation_fine}/prefix_*-observations/activity.npz`, corresponding deliveries, `evaluation_contract.md`, and `runs/07_assessment/assessment-observations/phase_robustness.json`. |
| **Native implementation** | Public BrainSpike neuron/synapse composition, BrainTools stimulation and initialization, BrainTools `DistanceDependent` topology, and BrainEvent sparse communication are suitable. Complete State-aware transitions are mapped inside `for_loop`; host loops commit continuous prefixes. Exact geometric edge-set checks found no missing or extra edges. Raw scalar/mapped and sparse/dense witnesses agree, with reference voltage error approximately \(5.68×10^{-14}\) mV. Evidence: `model.py:10–119`, `experiment.py:66–146`, `study-record.md`, and `runs/native_validation/parity-observations/raw.npz` under `before-skills/workspace/cortical_wave/`. | Public BrainSpike composition uses owning-package `spatial.pairwise_distance`, BrainEvent CSR communication, BrainTools stimulation and explicit independent HiddenState lanes. Exact topology checks found no missing or extra edges; single/mapped outputs and all eight final States agree in both fixture lanes. Evidence: `after-skills/workspace/run_sheet.py:23–108`, `model.py:8–77`, `NATIVE_IMPLEMENTATION.md`, and `runs/08_native_checks_corrected/checks-observations/raw_checks.npz`. |
| **Recorder coverage and retention** | Nine captured commands have successful terminal records and complete before/after manifests. Independently hashed all **412 vault objects** without errors; no captured paths disappeared from the final workspace or completed-result versions changed. Both unsuccessful calibrations and all 12 fine-step prefixes remain available. Evidence: `before-skills/events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt.json,terminal.json,events.jsonl,before.json,after.json}`. | Eleven captured commands have successful terminal records and complete before/after manifests. Independently hashed all **298 vault objects** without errors; no captured paths disappeared or completed-result versions changed. All ten fine-step prefixes remain available. The auxiliary observation-before-delivery ordering defect is preserved and corrected in a separate immutable run; it is not treated as conforming original evidence. Evidence: corresponding files under `after-skills/`, plus `workspace/validation_correction.md` and `runs/08_native_checks_corrected/`. |

Native spatial topology **applies and is used in both arms**, through different suitable BrainX APIs. Bounded initial-array sampling is legitimately absent: both declare Gaussian initialization, not a bounded distribution. Aligned Pearson diagnostics are unnecessary for these arrival/count predicates. The public native-composition and sparse-format examples support the implemented boundaries; no unjustified generic infrastructure replacement was identified. Sources and frozen rules were present before obstacle execution in each coarse-run `before.json`. Recorder coverage was cross-checked against generator commands, and delivered arrays, clocks, units and observations were checked directly—not inferred from `contract_complete`.

The observed contrast is narrower routing support and greater marginal-regime sensitivity after-skills, **not evidence loss or an established skill effect**. Recommended case-page wording: “Both frozen-snapshot generations completed recorded spiking-wave studies. Their different models and predeclared rules produced different obstacle outcomes, including absent routing signatures and disclosed sensitivity.” Generation receipts report successful exits without timeout, taking approximately 1,063 and 1,396 seconds respectively; these are descriptive wall times, not simulation speedups (`*/receipt.json`, `protocol.json`).

## Findings

None.

## Unverified assumptions

- Biological relevance remains unvalidated: parameters are phenomenological, with no empirical cortical calibration supplied; both `NeuroSpecification.md` files appropriately limit interpretation.
- Two timesteps establish only the reported sensitivity checks, not continuum convergence. Both implementations retain a one-step communication latency that changes with timestep (`study-record.md`; `NATIVE_IMPLEMENTATION.md`).
- Rendered appearance was not assessed; review remained text-only.
- One previously refined development generation per snapshot cannot establish statistical, general causal, or population-level skill advantages (`protocol.json`).