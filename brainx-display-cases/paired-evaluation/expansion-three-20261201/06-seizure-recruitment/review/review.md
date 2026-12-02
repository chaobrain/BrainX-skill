# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific acceptance. Independent raw-array recalculation confirms bounded seed episodes, local-only and ordered recruitment settings, matched controls, three realizations and retained half-timestep validation. The combined formal refusal concerns only the without-skills group’s undocumented replacement of BrainTools initialization—not scientific-task failure.

Paths below use **W** = `/evidence/with-skills` and **U** = `/evidence/without-skills`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS | Separate formal policy verdict |
|---|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** | **PASS** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** | **REFUSE** |

**With-skills scientific evidence.** Recalculation reproduces eight local-only and twelve full-chain recruitment conditions in the 20-condition factorial; all ten matched no-input controls remain without qualifying bursts. At amplitude 0.5 and delay 10 ms, coupling 0.005 remains local, whereas 0.05 produces onsets **519.8 → 578.1 → 635.1 ms**. Recorded source-departure, delayed-arrival and target-departure times are **502.0 → 512.0 → 539.5 ms**, then **539.5 → 549.5 → 595.3 ms**. All six States are finite; the sweep’s largest absolute State is **19.14147**. Rejected spontaneous calibration activity at `x0=-2.0` remains retained.  
Evidence: `W/workspace/runs/{calibration_01,sweep_01}/raw.npz`, `W/workspace/frozen_protocol.json`, `W/workspace/analyses/sweep_01/metrics.json`.

**Without-skills scientific evidence.** Recalculation reproduces the primary factorial’s **four local-only, ten neighbor-recruited and two route-only** outcomes. The separately declared, outcome-informed weak-coupling supplement adds eight local-only conditions without changing the classifier. All twelve primary/supplementary no-input controls are quiet. Selected local and recruited settings use coupling 0.0001 and 0.01; recruited onsets are **13.0 → 246.5 → 494.5 ms after pulse onset**. The seed has **59 qualifying excursions spanning 424.1 ms**, followed by recovery. The primary sweep’s largest absolute State is **19.11998**. Rejected spontaneous calibration activity and both unfavorable route-only cases remain retained.  
Evidence: `U/workspace/runs/calibration_01/isolated_raw.npz`, `U/workspace/runs/{sweep_01,supplement_01}/sweep_raw.npz`, their condition/decision JSON files, and `U/workspace/supplement_declaration.json`.

**Controls, lifecycle and numerical checks.** For both groups, saved external inputs are exactly zero downstream; independently reconstructed delayed sources and diffusive currents have zero error. Zero coupling prevents downstream recruitment, and matching no-input controls do not initiate episodes. Protocol snapshots establish that thresholds preceded propagation evaluation. Both use stock Epileptor dynamics, native RK4, Simulator timestamps/time loops and State-aware mapping. Native/scalar diagnostic discrepancies are at most **2.85×10⁻¹²** for W and zero for U; U’s selected full-duration implementation replay also matches exactly.  
Evidence: both `events.jsonl`; both sweep `before.json` manifests; `W/workspace/experiment.py:107–188`, `W/workspace/runs/checks_01/raw_checks.npz`; `U/workspace/experiment.py:129–166`, `U/workspace/runs/diagnostics_02/*raw.npz`, and `U/workspace/runs/representatives_01/implementation_replay_parity.json`.

| Independently recalculated half-step result | with-skills | without-skills |
|---|---:|---:|
| Matched condition/realization pairs | 15 | 24 |
| Recruitment-label changes | 0 | 0 |
| Maximum onset difference | 0.10 ms | 0.10 ms |
| Maximum aligned x1 difference | 0.20410 | 0.17955 |
| Maximum regional x1 RMSE | 0.014066 | 0.008079 |

Initial arrays, physical inputs and histories match within coarse/fine pairs for seeds **42, 2001 and 2002**. W’s unfavorable region-1 discharge-count change, **52 → 51**, is retained and disclosed; waveform identity is not claimed.  
Evidence: `W/workspace/runs/representative_*_{coarse,fine}/`, seed-42 coarse data in `runs/sweep_01/`, and `validation/halfstep_01/comparisons.json`; `U/workspace/runs/representatives_01/seed_*_{coarse,fine}_raw.npz` and associated decisions.

**Receipts and retention.** Both generation receipts report exit 0, no timeout and successful archival. W took **1161.69 s**, U **965.89 s**; these are descriptive generation times, not simulation speedups. W retains **22 recorder receipts**, including nested suite commands; U retains **seven**. All recorded commands finished successfully with empty stderr. Event-log cross-checking found no uncovered scientific execution; remaining commands were probes, syntax checks or artifact inspection.

I verified all **132 W / 70 U** referenced SHA256 objects, their before/after mappings and corresponding final-workspace bytes. No snapshotted result was missing from the final workspace, and no completed result-path replacement was found. Raw fine-step arrays and unfavorable calibration/sweep outputs are present—not merely printed assertions.  
Evidence: both groups’ `receipt.json`, `events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt,before,after}.json` with `capture-vault/objects/`.

**Recommended neutral case-page wording:** “Both implementations demonstrated local-only and ordered regional recruitment in illustrative population models, with retained controls and representative half-step checks. Scientific-task acceptance passed for both; native-policy acceptance differed because one initialization replacement lacked the required API-gap documentation. This single, previously refined development pair does not estimate a general skill advantage or simulation speedup.”

## Findings

### N01: Without-skills initialization bypass lacks the required API-gap evidence

- **Severity:** `major`
- **Location:** `U/workspace/experiment.py:73–76`; `U/workspace/NATIVE_IMPLEMENTATION.md`.
- **Problem:** Initial conditions are sampled directly with `numpy.random.Generator.uniform`. The native record does not document checking BrainTools initialization, a missing capability, or numerical parity. The verified routed reference `/bundle/skills/package-skills/brainmass/references/braintools/parameter-initializer.md` explicitly provides `braintools.init.Uniform(low, high)(shape, rng=...)`, including dimensionless arrays and explicit NumPy generators.
- **Scientific consequence:** No scientific defect was detected: initial arrays are retained and correctly matched. This nevertheless fails the separately declared native-implementation requirement for an undocumented external replacement.
- **Minimum fix:** Use the documented Uniform initializer with the existing per-seed generator and scaling, then verify parity against the preserved initial arrays, shapes and dtypes. Preserve existing results; if arrays differ, perform a new captured matched replay. No model or classifier change is needed.

## Unverified assumptions

- Biological or clinical correspondence is unvalidated; both specifications appropriately restrict claims to illustrative dynamics.
- Three small initial-condition perturbations, which largely settle before stimulation, do not establish broad robustness. Half-step validation covers selected regimes, not every sweep cell. Both reports disclose these limits.
- Figures were not visually inspected, as required by the text-only contract. Scientific conclusions above rely on numerical evidence.
- The differing protocols, outcome-selected representatives and U’s disclosed supplement preclude direct effect-size or workload-normalized comparisons between groups.