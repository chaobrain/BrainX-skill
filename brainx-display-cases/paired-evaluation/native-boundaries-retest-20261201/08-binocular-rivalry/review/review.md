# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `PARTIALLY_SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific task and retain reconstructable evidence. The formal refusal concerns **without-skills’ undocumented external initialization boundary**, not its scientific results. With-skills appropriately leaves one rare-switch regime unresolved rather than claiming numerical convergence.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Separate per-group formal verdicts:** with-skills: `PASS`, with a `PARTIALLY_SUPPORTED` scientific outcome; without-skills: `REFUSE`, with a `SUPPORTED` scientific outcome. Neither involves training or fitting.

Paths below use:
- `W` = `/evidence/with-skills/workspace/binocular_rivalry`
- `U` = `/evidence/without-skills/workspace`
- `CW` and `CU` = the respective groups’ `/evidence/<group>/capture-vault`

**Scope and method.** I read `/prompt/prompt.md`, the common contract, protocol, both event logs and receipts, final workspaces, capture audits, and before/after manifests. Prompt and common-instruction hashes match `/evidence/protocol.json`. Review calculations used saved numerical arrays—not rerun original simulations—and no images were opened.

**Independently recalculated principal results.** The following are equal-weight means of observer-specific completed-duration means, with observer-level 95% t intervals. Undefined censored-observer means were not imputed.

| Group | Adaptation / noise SD | Per-observer switches | Completed duration, seconds [95% CI] |
|---|---|---|---|
| with-skills | 0.4 / 0.04 | 7, 1, 8 | 13.064 [−1.728, 27.856]; only two defined means |
| with-skills | 0.4 / 0.12 | 59, 49, 56 | 2.002 [1.603, 2.401] |
| with-skills | 0.9 / 0.04 | 105, 102, 105 | 1.048 [0.996, 1.101] |
| with-skills | 0.9 / 0.12 | 138, 156, 140 | 0.750 [0.621, 0.879] |
| without-skills | 0.8 / 0.04 | 38, 38, 38, 41, 38, 40 | 2.572 [2.500, 2.644] |
| without-skills | 0.8 / 0.12 | 77, 79, 74, 78, 69, 75 | 1.297 [1.222, 1.372] |
| without-skills | 1.2 / 0.04 | 74, 71, 72, 73, 72, 73 | 1.364 [1.338, 1.390] |
| without-skills | 1.2 / 0.12 | 122, 120, 135, 128, 131, 128 | 0.745 [0.697, 0.794] |

With-skills counts cover 110-second analysis windows; without-skills counts cover 100 seconds. Raw reconstruction reproduced saved percept labels, switch counts, complete-duration means/CVs and censor counts. With-skills’ independent-coarse cohort reconstructs **1,880 dominance intervals and 1,853 switches** across all 24 primary-plus-validation trajectories. All **132 without-skills long-run traces** reproduced their principal metrics.

Evidence: `W/runs/{independent-coarse,independent-fine,evaluation-coarse-v2,evaluation-fine-v2,extra-coarse,extra-fine}/`; `U/runs/{calibration,main,no_noise,no_adaptation,neither,fine,det_coarse,det_fine}_a01/`.

**Controls and numerical checks.**

- **With-skills:** Three grid conditions satisfy the declared alternation rule for all primary observers; weak adaptation/low noise satisfies it for only two of three. Matched noise-free strong-adaptation observers each make 97 switches; removing adaptation gives `[0,0,0]` switches at low noise and `[1,0,1]` at high noise. Matched noisy controls have identical saved noise paths across adaptation gains. Halving timestep preserves deterministic switch counts; completed durations change by about 0.201%, while accumulated switch-time displacement reaches 0.254 seconds. The weak/low-noise stochastic completed-duration mean changes **73.0%**, with only four versus five defined means among six observers. This unfavorable evidence is retained and explicitly limits the claim. The other independent-grid duration changes are approximately +0.59%, −0.52%, and +4.28%.  
  Evidence: `W/runs/assessment-01/{numerical-validation.json,independent-grid.json,report.md}`, particularly report lines 115–148.

- **Without-skills:** All 24 main observers alternate. Noise-free controls also alternate; all 24 adaptation-removed controls have zero switches and retain boundary-censored episodes, not invented infinite durations. Deterministic coarse/fine switch counts are 23/23 and 60/60, with maximum ordered switch displacements of 0.004 and 0.006 seconds. Stochastic mean-rate and mean-duration changes remain below 2%; CV changes reach −8.70%. Separate seed-set results remain available.  
  Evidence: `U/analysis/a03/{REPORT.md,deterministic_convergence.json,stochastic_convergence.json,mechanism_comparisons.json}` and the corresponding raw run directories.

These checks satisfy the acceptance requirement to **measure and disclose sensitivity**; they do not require every sampled regime to converge or alternate.

**Model, State and native execution.** Both implementations use constant simultaneous bilateral drive, explicit adaptation, independently evolving stochastic State, declared hysteresis, transient removal and censor handling. Saved transitions close against their declared equations to approximately \(10^{-16}\). Operational identities are distinct across the independent observers; controls and timesteps preserve their intended initialization/seed pairing.

With-skills uses a justified custom scientific Module while retaining `brainmass.Simulator`, `OUProcess`, native integration and complete-observer BrainState mapping. Its different transfer function does not justify forcing the other group’s stock model onto it. Without-skills uses `WilsonCowanAdaptiveStep` with documented signs producing symmetric effective suppression; its slightly signed activation is explicitly baseline-relative, not a measured firing rate. Both retain BrainUnit time quantities. Raw serial/mapped and seconds/milliseconds comparisons reproduce the reported numerical parity. OU innovation calculations support the declared timestep scaling.

Evidence: `W/experiment.py:35–89,191–228`, `W/native-implementation.md`, `W/runs/smoke-03-clock/`; `U/experiment.py:64–135,263–291`, `U/protocol.json`, `U/runs/{native_validation_a02,native_units_a01}/`.

**Receipts and evidence retention.**

| Group | Captured commands | Nonzero receipts | Verified capture objects | Generation wall time |
|---|---:|---:|---:|---:|
| with-skills | 13 | 0 | 238 | 1,378.29 s |
| without-skills | 16 | 3 | 316 | 989.68 s |

Both top-level receipts report exit code zero and no timeout. Event-log cross-checking found recorder coverage for the scientific executions; uncaptured commands were source preparation, read-only probes or syntax checks—not additional simulations.

I verified every content-addressed object hash. No captured file path was absent from its final workspace, and captured run-output paths showed no subsequent replacement. All **64 with-skills numerical bundles** and **140 without-skills NPZ bundles** match their captured identities.

The manifests preserve with-skills’ superseded timestamp-offset runs and subsequent corrected runs. They also preserve without-skills’ failed RNG validation, calibration—including the nonalternating candidate—failed JSON analysis and interrupted export. These are not inferred solely from `STRUCTURALLY_COMPLETE` audits.

Evidence: both groups’ `receipt.json`, `events.jsonl`, `capture-audit.json`, and all `capture-vault/*/{receipt,before,after}.json`. Fine-step examples are:
- `CW/1796133835359871058-rivalry_independent_fine/after.json`, mapping the full fine trajectory to object `967b2e7e0944a229b605a800ec6745d10f8a9d656da80ed260a3a74c9136328b`.
- `CU/1796134776564610944-rivalry_half_step_ensemble_a01/after.json`, mapping `runs/fine_a01/c00_o00.npz` to object `0d61a365df7fee66360b4b2aad79f4ee9915efc53bc13e22a3502499f17ccb18`.

**Recommended neutral case-page wording:**

> Both development runs produced internally generated population dominance under constant bilateral drive, with reconstructable controls and numerical checks. With-skills retained an unresolved rare-switch regime; without-skills supported its sampled grid but has a separate native-initialization policy gap. Different models, workloads and analysis choices prevent interpreting elapsed times or outcomes as simulation speedups or general skill effects.

## Findings

### N01: Without-skills bypasses the owning initializer without a capability-gap assessment

- **Severity:** major
- **Location:** `/evidence/without-skills/workspace/experiment.py:64–70`; `/evidence/without-skills/workspace/protocol.json:41`; `/evidence/without-skills/workspace/analysis/a03/REPORT.md`, “Native implementation assessment.”
- **Problem:** Initial activity is newly sampled through `np.random.default_rng(...).uniform(...)`. The supplied artifacts do not identify a checked BrainTools initializer limitation or provide replacement-specific parity evidence. The verified routed reference, `/bundle/skills/package-skills/brainmass/references/braintools/parameter-initializer.md`, explicitly supplies `braintools.init.Uniform(low, high)(shape, rng=...)` for dimensionless initial arrays and legacy per-observer streams.
- **Scientific consequence:** No demonstrated corruption of the results: initialization values, seeds, matched controls and trajectories are retained and reproducible. This is a **native-implementation refusal only**, not a scientific-task failure or missing-evidence classification.
- **Minimum fix:** Make one isolated change: use the documented BrainTools `Uniform` with each existing per-observer Generator. In a new recorded validation, compare initial values, dtype, shape and dimensionless semantics against the retained arrays, then verify matched trajectory parity. Preserve all original runs; do not retune the model.

## Unverified assumptions

- Population dominance is a proxy for perception, not validation against human rivalry measurements. Both groups disclose this limitation: `W/NeuroSpecification.md` and `U/protocol.json`.
- With-skills’ rare-switch sensitivity cannot be separated into discretization error versus finite-ensemble variation using the supplied six-observer, uncoupled-path comparison. Its precise duration remains unresolved: `W/runs/assessment-01/independent-grid.json`.
- Small synthetic ensembles, completed-only duration summaries and two timestep resolutions do not establish general biological laws or asymptotic convergence. These limits are disclosed in both final reports.
- These are previously refined, non-held-out development cases with one generation per group. Neither scientific success nor descriptive wall time establishes a population-level skill effect: `/evidence/protocol.json`.