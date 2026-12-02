# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared illustrative scientific task: retained spikes support post-stimulus spatial propagation, matched circular silencing, quantitative nine-condition maps, and representative three-initial-condition/half-timestep checks. Independent recalculation found no discrepancies in principal reported metrics. The formal refusal concerns before-skills’ avoidable native-infrastructure replacements and after-skills’ incomplete recorder closure—not scientific-task failure. Neither experiment involves training or fitting.

Paths below are relative to `/evidence`, except skill references.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| before-skills | **PASS** | **REFUSE** — B-N1 | **COMPLETE** |
| after-skills | **PASS** | **PASS** | **PARTIAL** — A-E1 |

### Independent scientific checks

| Group | Recalculated evidence and supported scope |
|---|---|
| **before-skills** | At nominal inhibition, seed 2001 baseline slab arrivals were **15.9, 26.4, 36.6, 57.3 and 78.3 ms**, following stimulus offset at 6 ms; distal recruitment was 100%. Each nine-condition map contained two radius-zero crossings, four operational split/rejoin outcomes and three extinctions. All **27 coarse/fine phase pairs** agreed categorically; maximum per-pair median arrival error was **1.75 ms**, maximum individual error **4.1 ms**, within frozen tolerances. Six no-spark controls were silent. Raw patch spikes, matched-initialization differences and outside-drive differences were zero. Sources: `before-skills/workspace/cortical_wave/runs/evaluation_{coarse,fine}_01/planned-inputs/` and `prefix_*-{delivery,observations}/`; corresponding event lists and metrics under `analyses/evaluation_01/`. |
| **after-skills** | Nominal baseline distal 25%-arrival was **50.7 ms**, after the 3-ms stimulus, with eleven increasing strip-arrival increments. The map contained two baseline crossings, four operational split/rejoin outcomes and three extinctions. All **18 representative coarse/fine pairs** retained propagation and route categories; maximum distal-arrival difference was **0.55 ms**. Patch spikes were zero; actual drive, outside initialization, early activity and topology matched controls. Sources: `after-skills/workspace/runs/{sweep,robust_coarse,robust_fine}/planned-inputs/` and `prefix_*-{delivery,observations}/`; `runs/sweep_analysis/analysis-observations/`; `runs/validation/validation-observations/`. |

For both groups, strongest-inhibition extinction already occurs without an obstacle; neither supports **obstacle-induced extinction** in its sampled grid. Two-flank labels describe geometric activity signatures, not identified single-spike causal lineages. These limitations are stated in the before-skills report and after-skills’ completed `runs/report_handoff/handoff-observations/report.md`.

Frozen rules and analysis-source hashes match their first-intervention **before** snapshots: `before-skills/capture-vault/1796189145582316536-wave_evaluation_coarse_01/before.json` and `after-skills/capture-vault/1796190943723466859-sweep/before.json`.

### Receipts and retention

| Group | Recorder and raw-evidence assessment |
|---|---|
| **before-skills** | Generation exited 0 after **1,351.87 s**. All eleven captured attempts have terminal records and before/after manifests: ten successful commands and one preserved failed component check. All **369 referenced vault objects** independently matched SHA256. Full coarse/fine spikes, delivered inputs, unfavorable calibration results and failed-test arrays remain. The failed passive comparison had a 17.54-mV discrepancy because its stimulus crossed threshold; the separately retained corrected subthreshold test gives **2.84×10⁻¹⁴ mV** error. Sources: group `receipt.json`, `events.jsonl`, `capture-audit.json`; capture-attempt terminals; workspace `checks/components_{01,02}/`. |
| **after-skills** | Generation reached the host timeout after **1,800.80 s**, exit 143. Eighteen outer attempts have terminal records, including three preserved pre-step smoke failures; the nineteenth handoff command has a recorded child exit of 0 but lacks complete outer closure. All **488 manifest-referenced vault objects** independently matched SHA256. Fine-step activity, failed smoke evidence and unsuccessful calibration arrays remain. Sources: group receipts/events/audit; capture-attempt records; workspace `runs/robust_fine/`, `runs/smoke_01/02/03/`, and calibration directories. See A-E1. |

Cross-checking generator command logs found no unrecorded scientific execution. Package/API probes were not counted as scientific iterations. Committed delivery arrays, clocks, gains, masks and observed prefixes were checked against code and numerical observations; structural audit status alone was not treated as scientific proof. No snapshot-referenced observation file was found deleted from either final workspace.

### Native API applicability

| Question | Assessment |
|---|---|
| **Spatial topology** | Applies and is native in both: before-skills uses BrainTools `DistanceDependent`/`StepProfile`; after-skills uses BrainSpike `spatial.pairwise_distance` and BrainEvent `coo2csr`. Independent complete edge-set checks matched declared cutoffs and autapse policies. Sources: before `wave.py:73–88`, official API text retained in `before-skills/events.jsonl` item_25; after `model.py:73–98`, official API text in `after-skills/events.jsonl` item_21. |
| **Bounded initial-array sampling** | Not required by either declared Gaussian initialization. Both use unitful BrainTools `Normal` sampling and retain realized arrays. Matched conditions/timesteps reuse identical arrays; evaluation seeds differ. Absence of bounded-support sampling is legitimate. Sources: before `run.py:64–73`; after `model.py:101–105`; committed input bundles. |
| **Aligned Pearson diagnostics** | Legitimately absent: neither contract specifies an aligned continuous target or correlation claim. Spatial arrival, recruitment, silence and timestep diagnostics address this task directly. Sources: both specifications and frozen rule files. |
| **State lifecycle and orchestration** | Both execute complete stateful mapped transitions inside BrainState `for_loop`/`jit`, preserving continuation across serialization chunks. After-skills documents its narrow Delay mapping adapter and retains exact mapped/single-trajectory and all-final-State parity. Sources: before `wave.py:120–134`; after `model.py:131–179`, `NativeImplementation.md`, and `runs/components_02/stateful_parity-observations/raw.npz`. |

**Recommended neutral case-page wording:** “In this single development-case pair, both implementations produced supported illustrative propagation and silent-obstacle phase maps. The after-skills implementation used additional owning integration/conversion APIs, but its final recorder handoff remained incomplete. Models, workloads and analysis definitions differed; elapsed generation times are descriptive, not simulation speedups or evidence of a general skill effect.”

## Findings

### B-N1: Avoidable native infrastructure replacements

- **Severity:** major
- **Location:** `before-skills/workspace/cortical_wave/wave.py:35–40,84–88`; `study.md`.
- **Problem:** Membrane advancement manually implements the exponential integration step, and sparse compression manually constructs CSR pointers with NumPy. Verified owning replacements exist: `brainstate.nn.exp_euler_step` and `brainevent.coo2csr`. The study does not establish a capability gap for these replacements. Both APIs were documented in the frozen before-skills references, not introduced retrospectively.
- **Scientific consequence:** No numerical invalidity was found; analytical and sparse witnesses agree. This prevents native-minimality endorsement independently of scientific completion.
- **Minimum fix:** Compare an otherwise unchanged membrane implementation using `exp_euler_step` on identical retained inputs. Separately replace pointer construction with `coo2csr`, preserving its ordering contract and verifying exact topology/event-product parity. References: `/bundle/skills/package-skills/brainstate/references/simulation-environment.md` and `/bundle/skills/package-skills/brainevent/references/sparse-formats.md`.

### A-E1: Original outer recorder closure is incomplete

- **Severity:** major
- **Location:** `after-skills/capture-vault/1796191528889092281-report_handoff/`; `after-skills/capture-audit.json`.
- **Problem:** The attempt lacks original `terminal.json` and `after.json`. Its append-only events record child exit 0, and the workspace contains a completed inner handoff bundle, but neither replaces the missing outer records.
- **Scientific consequence:** Numerical experiments remain assessable and supported, but complete immutable command/source/output closure cannot be certified for the handoff.
- **Minimum fix:** Recover original closure records only if independently preserved. Otherwise retain **PARTIAL** permanently for this attempt; any subsequent handoff must have a new identity. The host interruption summary and audit terminal cannot retroactively complete it.

### A-D1: Public entry point remains stale

- **Severity:** minor
- **Location:** `after-skills/workspace/README.md`; `report.md`; `RUN_INDEX.md`; `runs/report_handoff/handoff-observations/report.md`.
- **Problem:** README points to the preliminary root report, which still says only the specification exists. Completed results reside in the nested handoff report; several links there assume a workspace-root location. The run index also retains completed analyses as “pending.”
- **Scientific consequence:** Readers can mistake completed science for missing results and encounter broken evidence links. Underlying numerical evidence is retained.
- **Minimum fix:** Publish a new, correctly linked handoff/index pointing to the existing immutable artifacts; do not overwrite completed result directories.

## Unverified assumptions

- Biological realism and generalization beyond these calibrated illustrative networks are untested and are not required for the scoped outcome.
- Three initial-voltage realizations establish limited sensitivity, not population uncertainty or topology robustness. After-skills’ half-step checks cover representative propagating inhibition levels, not its strongest-inhibition regime.
- Rendered figure appearance and browser behavior were not inspected, as required by the text-only restriction.
- One generation per frozen snapshot cannot establish statistical skill effects or general causal superiority.