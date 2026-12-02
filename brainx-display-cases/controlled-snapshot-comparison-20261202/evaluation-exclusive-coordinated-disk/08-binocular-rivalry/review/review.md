# BrainX iteration review

- **OUTCOME:** `PASS`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **NEXT_ACTION:** `ADVANCE_TO_VISUALIZATION`

## Good-enough reason

Both groups independently satisfy the predeclared illustrative scientific acceptance: internally generated alternation under constant bilateral input, twelve independent grid observers, matched mechanism removals, observer-level uncertainty and censoring, and retained half-timestep evidence. Independent recalculation reproduced the reported observer summaries and percept labels; full-data checks found finite dynamics, correct delivered inputs and consistent State continuation. Support is limited to sampled regimes and duration statistics—not precise long-horizon switch timing or human mechanism identification. The formal policy verdict above is separate from the three dimensions below. Here **B** denotes `/evidence/before-skills/workspace`, and **A** denotes `/evidence/after-skills/workspace/rivalry`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| before-skills | **PASS** | **PASS** | **COMPLETE** |
| after-skills | **PASS** | **PASS** | **COMPLETE** |

**Independently recalculated primary results.** Durations are means across three observer-specific completed-interval means, with descriptive 95% Student-t intervals. Censored intervals are excluded, not imputed.

| Adaptation; noise SD, before / after | before-skills: duration seconds; switches | after-skills: duration seconds; switches |
|---|---|---|
| 0.45; 0.04 / 0.03 | 3.305 [3.145, 3.466]; 33, 34, 32 | Undefined; 0, 1, 0 |
| 0.45; 0.16 / 0.12 | 1.020 [0.807, 1.232]; 100, 99, 112 | 2.071 [1.943, 2.199]; 53, 51, 54 |
| 0.90; 0.04 / 0.03 | 1.141 [1.096, 1.186]; 96, 94, 96 | 1.177 [1.146, 1.208]; 92, 93, 94 |
| 0.90; 0.16 / 0.12 | 0.514 [0.489, 0.539]; 199, 196, 207 | 0.740 [0.703, 0.776]; 148, 142, 147 |
| Raw and derived evidence | `B/runs/production_001/chunk*-observations/raw.npz`; `B/runs/analysis_001/{observer_summary.json,all_intervals.csv,all_switches.csv}` | `A/runs/main_01/prefix*-observations/raw.npz`; corresponding delivery clocks; `A/runs/analysis_01/main-observations/{observers.json,intervals.csv,transitions.csv}` |

| Audit aspect | before-skills | after-skills |
|---|---|---|
| **Matched controls and interpretation** | Strong adaptation without noise produced 88 switches per observer. Adaptation removal retained alternation at high noise, but not low noise. Both-removed controls did not switch. These support conditional adaptation-driven and noise-driven alternation. | Strong adaptation without noise produced 84 switches per observer. Adaptation-removed controls never switched; weak-adaptation/noise-free controls also did not alternate. Joint contribution, rather than noise-only sufficiency, is supported at these settings. |
| **Control evidence** | `B/runs/production_001/{config.json,planned-inputs/initial_rates.npy,chunk*-delivery/delivered_inputs.npy}`; `B/runs/analysis_001/condition_summary.json` | `A/runs/main_01/planned-inputs/{config.json,initial_r.npy}`; `prefix*-delivery/delivered.npz`; `A/runs/analysis_01/main-observations/groups.json` |
| **Seeds, State and numerical checks** | Twelve distinct parent realizations; control copies share only their declared initialization/innovations. Additional seeds 3001–3003 have complete 1-ms and 0.5-ms traces. Recalculated median paired duration changes were at most 2.83%; mean switch-rate changes at most 1.00%. | Twelve distinct parent realizations with matched control copies. Additional seeds 2011–2013 cover the grid **and controls** at both timesteps. Grid mean-duration changes were at most 0.924%; switch-rate changes at most 0.364%. Aligned OU endpoint error was 2.28×10⁻¹⁵. |
| **Numerical evidence** | `B/runs/convergence_{coarse,fine}_001/`; `B/runs/analysis_001/stochastic_convergence.json`; `B/runs/validation_002/` | `A/runs/validation_{coarse,fine}_01/`; `A/runs/analysis_01/numerical-observations/`; `A/runs/smoke_03/parity-observations/` |
| **Native execution** | `brainmass.Simulator`, complete-transition `vmap2`, semantic State filters, explicit mapped initialization, BrainUnit time constants and native `exp_euler_step`. | `brainmass.Simulator`, complete-transition `vmap` with explicit State instances, deliberate reset/continuation, BrainUnit time constants and native `exp_euler_step`. |
| **Custom boundaries** | Custom symmetric rivalry equations and supplied-innovation exact OU recurrence have documented capability reasons and retained analytical/scalar/mapped parity. | Corresponding model and OU gaps are documented against saved official API text, with analytical, replay and isolation evidence. |
| **Native evidence** | `B/model.py:7–77`; `B/experiment.py:126–160`; `B/brainx-study-record.md`; `B/runs/validation_002/analytic_parity_raw.npz` | `A/model.py:16–82`; `A/experiment.py:129–178`; `A/brainx-study-record.md`; `A/api-docs/{adaptive,ou,vmap}.txt`; smoke parity arrays |

| Requested API applicability | Assessment |
|---|---|
| **Native spatial topology** | Legitimately absent in both: these are two lumped populations, not spatially embedded networks. See both `NeuroSpecification.md` files and model transitions. |
| **Bounded initial-array sampling** | After-skills uses executed `braintools.init.Uniform(0.05, 0.15)` sampling (`A/experiment.py:51–63`). Before-skills declares Gaussian perturbations through BrainState randomness, not a bounded distribution (`B/experiment.py:64–68`); saved initial rates remain within the normalized domain. A bounded distribution was not required by its contract. |
| **Aligned Pearson diagnostics** | Legitimately absent in both. No Pearson coefficient is claimed. After-skills saves an explicitly named lag-product moment, not a mislabeled Pearson statistic (`A/analyze.py:139–145`); before-skills reports noise SD (`B/analyze.py:135`). |

| Recording and retention | Evidence-backed assessment |
|---|---|
| **before-skills** | Ten outer captures: eight successful commands and two preserved failures. All original before/after manifests and finished outer terminals exist. Independently hashed **1,079 objects** and checked **283 bundle manifests**, without damage, missing captured files or changed completed-run evidence. The failed serialization and unfavorable unit-probe validation remain traceable. Sources: `/evidence/before-skills/{events.jsonl,capture-audit.json}`, `capture-vault/*/{before.json,after.json,terminal.json}`, and `B/runs/{smoke_001,validation_001}/`. |
| **after-skills** | Eight outer captures: six successful commands and two preserved pre-execution failures. All original before/after manifests and finished outer terminals exist. Independently hashed **408 objects** and checked **99 bundle manifests**, with no missing, damaged or subsequently altered run evidence. Sources: `/evidence/after-skills/{events.jsonl,capture-audit.json}`, `capture-vault/*/{before.json,after.json,terminal.json}`, and `A/runs/smoke_{01,02}/`. |
| **Coverage beyond structural audit** | Event-log review found no uncovered scientific execution. Actual delivered innovations, constant drives, clocks and observed prefixes matched the code and saved trajectories. Every reconstructed percept label matched; rate/adaptation recurrence residuals were ≤1.12×10⁻¹⁶. Fine-step evidence survives in both final workspaces and vault objects; **no evidence loss was found**. Inner failed file-contract statuses document retained failures, not missing outer terminal records. |
| **Receipts** | Both generator processes exited normally without timeout: before **1,731.70 s**, after **1,497.82 s**. These are descriptive generation wall times, not simulation speedups (`/evidence/{before-skills,after-skills}/receipt.json`). Separate audit terminals record audit completion only. |

## Findings

None.

## Unverified assumptions

- **Precise deterministic phase remains unresolved.** Before-skills’ strong-adaptation representative has recalculated aligned rate maximum error **0.9299** and RMS **0.2322**; after-skills’ maximum deterministic rate RMSE is **0.21447**. Both disclose their failed pointwise criteria while preserving stable duration conclusions. Exact switch schedules should not be presented as converged (`B/runs/analysis_001/deterministic_convergence.json`; `A/runs/analysis_01/numerical-observations/group_checks.json`).
- **Human biological validity is untested.** Parameters and neural-to-percept mappings are explicitly phenomenological; neither arm contains empirical observer measurements or parameter fitting. This does not invalidate the delegated illustrative task (both `NeuroSpecification.md` files).
- **A snapshot-level causal advantage is unestablished.** After-skills has fewer alternating declared cells and no noise-only alternation, but drive, inhibition, timescales, initialization, noise levels, thresholds and update conventions differ. These are observed scientific contrasts, not a matched regression or general skill effect. Recommended case-page wording: **“Both generations met the illustrative acceptance and retained unsuccessful and fine-step evidence. Their different operating points produced different rivalry regimes; both disclosed deterministic phase sensitivity. This single development pair establishes neither a general skill advantage nor simulation speedup.”** (`/evidence/protocol.json`; both specifications and model files).