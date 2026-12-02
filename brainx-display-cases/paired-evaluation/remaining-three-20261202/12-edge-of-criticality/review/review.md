# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `PARTIALLY_SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared **scientific-task** acceptance: recurrent spark-triggered fading and operational persistence are supported, while a narrow high-variability region remains honestly unresolved. The formal refusal concerns native-policy documentation and incomplete capture closure—not a scientific refutation.

Paths below are relative to `/evidence`. **W** means `with-skills/workspace`; **N** means `without-skills/workspace`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **PARTIAL** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Independent numerical reconstruction.** I recalculated post-seed counts, persistence/extinction/censoring labels, both avalanche binnings, avalanche sizes/durations/endpoints, variability and network-cluster bootstrap intervals from the saved rasters and numerical State evidence. These matched the saved assessments; the reconstructed response cubes and bootstrap variance arrays agreed exactly.

- **With-skills:** 18 gains × eight topologies × three placements: 432 sparked conditions and 432 silent controls. There were zero numerical failures, 294 high-activity/horizon-censored sparked outcomes and zero unknown outcomes. Gain **1.2** was the sole eligible high-variability sample: \(V[\log(1+S)]=0.893519\), 95% topology-bootstrap interval **[0.524329, 1.120212]**; all 24 responses extinguished. The unrestricted maximum at gain 1.5, **2.672706**, included 9/24 persistent outcomes and correctly failed eligibility.  
  Evidence: `W/runs/heldout_01/topology_2001` through `topology_2008` (`raw.npz`, State and network/input files); `W/runs/heldout_analysis_01/{conditions.json,avalanches.json,bootstrap_raw.npz,candidate_decision.json}`.

- **Without-skills:** 22 gains × eight networks × three sparks: 528 sparked conditions and 176 silent deterministic controls. There were zero numerical failures, 278 persistent/horizon-censored sparked outcomes and zero unknown outcomes. Gain **2.2** was the sole eligible high-variability sample: variance **0.482762**, 95% network-bootstrap interval **[0.146385, 0.675337]**. Persistence increased from 0/24 there to 5/24 at 2.3 and 24/24 at 3.0.  
  Evidence: `N/runs/heldout_sweep_06/network_2001` through `network_2008`; `N/results/analysis_09/{trial_metrics.csv,all_avalanches.csv,gain_summary.csv,network_statistics_and_bootstrap.npz}`.

Neither result supports an interval with three qualifying adjacent samples. Reporting unresolved width is explicitly permitted by `protocol.json`; it is not a scientific-task failure.

**Protocol, controls and State.** Both implementations use actual sparse recurrent E/I propagation, finite sparks and no continuing external drive or intrinsic firing noise. Within each realization, topology, inhibition, initialization and placements remain matched across gains. Calibration uses seed 1001 separately from evaluation seeds 2001–2008; initialization seed 42 is recorded. Both studies are forward simulations, not training or fitting. Network-level resampling preserves repeated sparks within their network.

The frozen plans were present before evaluation and retain their original hashes: W’s `AnalysisPlan.md` and `Protocol.json` appear in `with-skills/capture-vault/1796143209033313881-heldout_01/before.json`; N’s two protocols appear in `without-skills/capture-vault/1796144571962352522-heldout_sweep_06/before.json`. W fixes one voltage realization across networks; N declares network-specific heterogeneous initialization. Those are different, disclosed uncertainty scopes—not mismatching controls.

**Numerical checks.**

- W’s six isolated/batched conditions match exactly across saved spikes, analog monitors and final State. Its original half-step checks preserve all 12 labels, with maximum response-count change **2.144%**. The separately labeled, post-selection gain-1.2 diagnostic preserves four labels but changes one sparked count from **201 to 184 (−8.46%)**. Large trajectory differences, including a **155.54 mV** matched-clock voltage discrepancy, are retained and disclosed; eventwise convergence is not claimed.  
  Evidence: `W/runs/{parity_01,coarse_validation_01,fine_validation_01,candidate_coarse_01,candidate_fine_01}`, `W/DiagnosticValidationPlan.md`, `W/runs/step_comparison_02/comparison.json`.

- N’s representative half-step rasters reproduce the coarse physical-grid events exactly, with no intervening fine-grid spikes and no count or label disagreements. Saved impulse traces support the declared delay compensation: requested delays 1.0/1.1 ms yield matched **1.2 ms** delivery lag at steps 0.2/0.1 ms. Isolated/batched sparse outputs and final State agree exactly; sparse/dense spikes and diagnostics also agree. Final saved weights reproduce the frozen excitatory gains and unchanged inhibition.  
  Evidence: `N/runs/{delay_probe_04,delay_compensated_05,halfstep_07,parity_timing_08}` and held-out `raw.npz` files.

These are representative checks, not full-grid transition-location convergence.

**Receipts and retention.** W timed out with exit 137 after **1810.67 s**; N exited 0 after **798.49 s**. W has 28 captures: 19 successful, eight failed and one unfinished audit. N has ten finalized captures, including one preserved failed delay probe (`*/receipt.json`, `*/capture-audit.json`).

I cross-checked both event logs against capture receipts rather than treating structural audits as coverage proof. No unrecorded scientific simulation was identified. All **328 W** and **167 N** manifest-referenced content objects passed SHA-256 verification. All **752 W** and **189 N** manifest-listed final-workspace files matched their latest snapshots; no snapshot-listed path was missing. Failed/calibration outputs and raw fine-step evidence remain available—not merely printed assertions. W’s unfinished final capture is the exception described below.

Saved synchronized warm times were **0.423273, 0.417196, 0.426317 s** for W’s 18-lane workload and **0.295083, 0.290801, 0.328176 s** for N’s three-lane workload, separately from first-call compilation/warm-up (`W/runs/timing_01/timings.json`; `N/runs/parity_timing_08/timings.json`). Neither these nor agent elapsed times establish speedups or population-level skill effects.

**Recommended neutral case-page wording:**  
“Both generated recurrent E/I networks exhibited spark-triggered fading and finite-horizon persistent activity. Frozen analyses identified high-variability nonpersistent sampled points but did not resolve narrow regions or demonstrate criticality. Raw numerical checks were retained. Native-policy compliance and capture closure differed. This previously refined, single-generation development pair does not estimate a general skill advantage.”

## Findings

### NATIVE-01: Without-skills custom boundaries lack the required capability-gap justification

- **Severity:** major
- **Location:** `N/experiment.py:51–64, 98–110, 126–151`; `N/native_api_checked.json`; `N/README.md`.
- **Problem:** NumPy constructs physical parameter distributions, while custom rollout/reset/readback machinery accesses Simulator-private `_holder_*` attributes. The API catalog does not supply the required capability-gap account identifying checked alternatives, exact missing capabilities, smallest necessary custom boundary and parity evidence for those replacements. Sparse/dense simulation parity does not establish an initializer or public-orchestrator gap.
- **Scientific consequence:** This does **not** invalidate the reconstructed matched-gain effects. It prevents certification of the smallest suitable native implementation and leaves readback dependent on private implementation details.
- **Minimum fix:** Provide the missing boundary-specific gap assessment. Check the verified `braintools.init.Normal`/`init.param` route for Gaussian initialization and the documented Simulator recorder/`SimulationResult.spikes` lifecycle for readback. Explain precisely where batching or comprehensive State export requires a lower-level boundary, retaining unit, shape, State and numerical parity evidence. Do not change the scientific model merely to resemble an example.

### EVIDENCE-01: With-skills final audit never closed

- **Severity:** minor
- **Location:** `with-skills/receipt.json`; `with-skills/capture-audit.json`; `with-skills/capture-vault/1796144068616885347-evidence_audit_01/receipt.json`; `with-skills/events.jsonl`, item 75; `W/runs/evidence_audit_01`; `W/report.md`.
- **Problem:** The final audit receipt remains `running`, with no exit code or `after.json`. The linked `runs/evidence_audit_01/audit.json` does not exist. Thus the package is not fully closed despite the completed scientific outputs.
- **Scientific consequence:** No required simulation or fine-step arrays were found missing, so scientific acceptance remains PASS. Evidence completeness is nevertheless PARTIAL.
- **Minimum fix:** Preserve and explicitly label this audit as interrupted. Supply a new, separately captured supplemental audit and correct the report link; do not fabricate closure for the original capture.

## Unverified assumptions

- Persistence beyond the respective 500/501 ms horizons, biological applicability, universality and true criticality are unestablished and explicitly outside both reports’ supported claims (`W/NeuroSpecification.md`, `W/report.md`; `N/protocol_precalibration.json`, `N/results/analysis_09/REPORT.md`).
- Eight networks and representative timestep checks cannot establish precise population boundaries or full-sweep convergence. Neither study claims those results.
- Figure appearance was not assessed: review remained text-only as required.