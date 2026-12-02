# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `PARTIALLY_SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups completed scientifically sufficient controlled mechanism experiments, including unfavorable and unresolved results. Independent reconstruction supports their principal numerical conclusions. The aggregate formal refusal concerns the without-skills implementation-policy gaps and minor reporting corrections—not failure of either scientific task.

Paths below are relative to `/evidence`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Separate formal BrainX policy verdicts:** with-skills **PASS**, eligible to advance to visualization; without-skills **REFUSE**, return for the findings below. Neither result is merely a clarification awaiting results.

**Scientific implementation and protocol.** Both implement recurrent direction rings and two-dimensional periodic grid populations with divisive inhibition, declared adaptation/theta terms, and distributed shifted spatial inputs. Neither transition commands grid position from a decoder or assigns alternating directions by cycle parity. Both use `brainmass.Simulator` and registered BrainState dynamical State.

- With-skills branches five conditions from the same seven-State checkpoint after a common prefix; adaptation-off removes ring feedback only.
- Without-skills starts every condition from identical four-State arrays at time zero; adaptation-off removes adaptation in both populations.
- Both retain identical condition-matched forcing and physical trajectories, initialization seed 42, calibration seed 1001, and evaluation seeds 2001–2003. These are forward simulations, not training or target fitting.

Evidence: `with-skills/workspace/{NeuroSpecification.md,MODEL.md,model.py,experiment.py,config_frozen.json}`; `without-skills/workspace/{SPECIFICATION.md,ANALYSIS_FROZEN.md,theta_sweeps/model.py,theta_sweeps/run.py,config/frozen.json}`.

**Independent numerical reconstruction.** I recalculated population decodes, periodic lifting, cycle components, side classifications and permutation counts from the raw rates—not merely the supplied assessments.

| Group | Reconstructed principal results |
|---|---|
| with-skills | All **1,080** scored cycle slots retained. Fast straight running and turning produce **23/23** switches in both populations for every realization: raw permutation \(p=0.001\), frozen Holm-adjusted \(p=0.009\). Slow-running alternation remains undefined because lateral signs are insufficient. Fast/turning radial alignment is approximately **0.995/0.996**, while tangential alignment is approximately **0.361/0.360**. |
| without-skills | All **1,440** scored cycle slots retained. Every baseline sequence produces **31/31** opposite-side pairs and **30/30** alternating triplets in both populations, with \(p=0.001\). Mean angular cosine is approximately **0.463**, **0.828**, and **0.627** for slow, fast and turning protocols: the frozen strong-alignment criterion passes only for fast running. |

Across both groups, reconstructed side labels matched saved labels, and all **90 × 999** permutation-count arrays per group reconstructed exactly. Unknown cycles were not bridged. Controls preserve upstream ring activity under projection-off, but remove resolved downstream alternation; adaptation/theta removals often yield unknown sides rather than measured zero alternation. The reports disclose these distinctions.

Evidence: `with-skills/workspace/runs/evaluation_01/*/{inputs.npz,baseline.npz,adaptation_off.npz,theta_off.npz,both_off.npz,projection_off.npz}` and `runs/analysis_01/`; `without-skills/workspace/runs/evaluation_v1/{protocol.npz,sequence_order.json}` and each condition’s `raw.npz`, cycle and null files; both final reports.

**Numerical bounds and figures.** Raw half-step baseline and adaptation-off evidence exists for turning seed 2001. Recalculation reproduced:

- With-skills: baseline direction RMS **0.013746 rad**, position RMS **1.115 mm**.
- Without-skills: baseline direction RMS **0.506606°**, grid-phase RMS **0.021464 rad**.
- Neither representative comparison changes cycle-side classifications. Complete starting State and held forcing match.
- Representative isolated/batched maximum observable discrepancies are **0** and **6.676×10⁻⁵**, respectively.

With-skills also preserves its unfavorable auxiliary translation result: **2.28882×10⁻⁵** exceeds its declared **2×10⁻⁵** tolerance. This does not invalidate its separately passing batch-parity check or establish whole-study convergence.

Both groups supply six figure families and ten arrows reconstructing from raw ring activity, actual physical origins and declared vector lengths. No images or rendered pages were opened.

Evidence: `with-skills/workspace/runs/{halfstep_01,fine_analysis_02,parity_01,attractor_validation_01,figures_02}/`; `without-skills/workspace/runs/{halfstep_v1,parity_v1}/`; `without-skills/workspace/results_v1/{halfstep_sensitivity.json,arrows.json,trajectory_figure_data.npz,figure_and_report_source.py}`.

**Receipts and retention.**

| Group | Receipt elapsed time | Timeout | Recorder attempts | Failed scientific commands |
|---|---:|---|---:|---:|
| with-skills | 1,753.10 s | No | 16 | 1 |
| without-skills | 1,162.07 s | No | 9 | 3 |

Evidence: each group’s `receipt.json`, `capture-audit.json`, and `events.jsonl`.

I cross-checked event-log commands against capture receipts and before/after manifests. Every identifiable scientific execution used the recorder; exempt commands were read-only probes, text inspection or syntax checks. I verified all **457** with-skills and **294** without-skills object hashes. All **639** and **312** files in the respective final capture manifests match the final workspaces. No completed run artifacts changed between successive captures; no captured unfavorable or fine-step file was absent from the final workspace.

In particular, raw fine-step data are independently retained by:

- `with-skills/capture-vault/1796144257852450165-halfstep_01/after.json`
- `without-skills/capture-vault/1796142828971131950-halfstep_v1/after.json`

Their mapped objects verified successfully. Failed calibrations, all completed calibration candidates, superseded analyses and unfavorable controls remain traceable. Structural capture completeness therefore agrees with—but was not substituted for—the event and raw-array audit.

**Recommended neutral case-page wording:** “Both groups completed controlled synthetic direction–grid experiments satisfying the scientific acceptance boundary. Their different frozen models and analyses produced conditional alternation with protocol-dependent or unresolved alignment. Native implementation was accepted for with-skills and refused for without-skills because suitable infrastructure was bypassed without sufficient capability-gap justification. Required numerical evidence was retained in both groups. These refined, non-held-out development examples do not estimate a population-level skill effect; elapsed times are descriptive, not simulation speedups.”

## Findings

### NI-01: Without-skills infrastructure replacements lack sufficient capability-gap justification

- **Severity:** `major`
- **Location:** `without-skills/workspace/theta_sweeps/model.py:95–102,110–116`; `theta_sweeps/run.py:60–63`; `NATIVE_IMPLEMENTATION.md:9–13`.
- **Problem:** NumPy directly generates initialization perturbations and Gaussian forcing. The native assessment acknowledges this as a choice rather than a demonstrated limitation, but does not establish the required BrainTools gap. The routed initializer reference explicitly supports `braintools.init.Normal(...)(shape, rng=numpy_generator)`, preserving host serialization and explicit streams. The hand-written exponential updates also duplicate the verified `brainstate.nn.exp_euler_step` operation without demonstrating a contract limitation. Existing parity witnesses validate numerical behavior, not the claimed necessity of these replacements.
- **Scientific consequence:** This is a **native-policy refusal**, not invalidation of the scientific comparisons: saved forcing, matched State and raw trajectories make those comparisons reconstructible.
- **Minimum fix:** In fresh, separately captured checks, first compare `braintools.init.Normal` against the existing initialization/forcing schedule, retaining stream, shape, dtype and value parity. Separately compare `brainstate.nn.exp_euler_step` using frozen-source drifts, or document a concrete capability gap. Preserve all existing evidence. Verified references: `/bundle/skills/package-skills/brainmass/references/braintools/parameter-initializer.md` and `/bundle/skills/package-skills/brainstate/references/simulation-environment.md`.

### PR-01: Without-skills source-version correction overstates object-type verification

- **Severity:** `minor`
- **Location:** `without-skills/workspace/SOURCE_VERSION_CORRECTION.md:3`; `sources/code_tree.json`; `final_report_v2/verified_source_version.json`.
- **Problem:** The correction categorically identifies `cc5f629c…` as the Git tree object SHA. Canonical reconstruction from the retained root tree entries instead yields `6fae27afd2aad3276be2ec8521a7de80ab562b31`; all ten nested tree identities reconstruct correctly. The response’s top-level identifier alone does not establish the asserted object type. The inspected file blobs do verify.
- **Scientific consequence:** Repository-object labeling remains inaccurate, but exact adopted source contents remain pinned; the numerical conclusions are unaffected.
- **Minimum fix:** Add a new provenance note distinguishing the returned API/reference identifier from the reconstructed tree identity. Retain the verified file-blob and SHA-256 identities without asserting an unverified commit/tree classification.

### FG-01: Without-skills population heatmaps misregister sample centers

- **Severity:** `minor`
- **Location:** `without-skills/workspace/theta_sweeps/report.py:232–248`; `theta_sweeps/model.py:19–20`.
- **Problem:** `imshow` receives sample-center endpoints as image edges. For the 100-unit ring, displayed preference centers are shifted **1.8°** from their actual preferences. The 24-bin torus maps likewise shift centers by **π/24** per axis; time extents also misregister endpoint samples.
- **Scientific consequence:** Population-map coordinates and overlays are slightly misregistered. This does not alter reconstructed metrics or the correctly located ten trajectory arrows.
- **Minimum fix:** Export corrected figures to a new directory using bin-edge extents derived from actual sample centers; retain prior exports. No simulation rerun is needed.

## Unverified assumptions

- Biological parameter calibration, exact publication reproduction and generalization beyond these synthetic regimes are not established—and are appropriately excluded from the reports’ claims. See both specifications and source-scope documents.
- Representative half-step and batch checks do not establish whole-study timestep, spatial-resolution or parameter robustness.
- Projection-off tests the declared input pathway, not uniquely biological mediation; without-skills also removes that pathway’s baseline spatial drive.
- Visual appearance remains unassessed by instruction. Different workloads, analysis definitions and one generation per refined development group preclude skill-effect or speedup inference.