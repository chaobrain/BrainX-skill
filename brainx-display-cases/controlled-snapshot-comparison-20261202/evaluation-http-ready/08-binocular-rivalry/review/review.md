# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific acceptance independently. Whole-data reanalysis reproduced dominance labels, switches, intervals, censoring and observer statistics without discrepancies. Delivered inputs remained constant bilaterally; stochastic scaling, independent observer streams and chunk-to-chunk State continuity were supported by raw evidence. Matched controls and retained half-step outputs support the bounded, phenomenological mechanism claims. The formal refusal concerns one outstanding **after-skills native-analysis policy issue**, not scientific-task failure. Neither group performed training, fitting or empirical parameter calibration.

Paths below abbreviate `/evidence/before-skills/workspace/rivalry` as **B**, and `/evidence/after-skills/workspace/binocular_rivalry` as **A**.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| before-skills | **PASS** | **PASS** | **COMPLETE** |
| after-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Independent scientific assessment**

| Check | before-skills | after-skills |
|---|---|---|
| Primary grid | Twelve observers. Switch-count triplets, in declared grid order: **0/0/0; 23/22/23; 45/45/44; 78/83/78**. Complete-duration condition means: undefined, **4.337, 2.231, 1.232 s**. | Twelve observers. Triplets: **11/11/11; 41/31/37; 57/55/56; 100/93/95**. Means: **9.351, 2.735, 1.798, 1.027 s**. |
| Controls | Strong-adaptation/no-noise controls switched **38** times, with mean complete duration **2.64546 s**. Weak-adaptation/no-noise and adaptation-removed controls remained locked. Initial arrays and innovations matched all **24** declared grid/removal pairs exactly. | Strong-adaptation/no-noise controls switched **47** times, with mean **2.11075 s**. Weak-adaptation/no-noise controls remained locked. Adaptation-removed/high-noise counts were **0/0/1**; the unfavorable rare escape is reported. Controls share initialization but deliberately use independent noise streams, as predeclared—not identical stochastic counterfactual paths. |
| Uncertainty and censoring | Recomputed observer-level Student-t intervals and every saved censor flag matched. Persistent dominance remains double-censored, with undefined complete-duration moments. | Observer-level intervals, mixed exposure, censoring and event times matched. Additional seeds broaden the low-gain/low-noise duration estimate: primary mean **9.351 s**, six-observer mean **10.442 s**. |
| Half timestep | Twelve additional stochastic observers retained identical switch counts. Largest finite condition-mean duration change: **0.0283%**. Deterministic median change: **0.0756%**. Aligned OU discrepancy: **2.22×10⁻¹⁵ mV**. | Six seeds per grid condition retained identical switch counts. Largest mean-duration change: **0.1514%**. All nine deterministic controls met their timing criterion; maximum switch discrepancy **36.5 ms**. Aligned OU discrepancy: **1.94×10⁻¹⁵**. |

Evidence: **B** `runs/{main_01,validation_coarse_01,validation_fine_01,deterministic_coarse_01,deterministic_fine_01}/prefix_*-{delivery,observations}/`, and `analyses/analysis_01/{observers.csv,intervals.csv,*-observations/percept_labels.npz,convergence.csv}`; **A** `runs/{evaluation_coarse_01,evaluation_fine_01,additional_coarse_01,additional_fine_01}/chunk*-{delivery,observations}/`, and `runs/analysis_01/aggregate-observations/{all_observers.csv,all_intervals.csv,all_switches.csv,numerical_validation.json}`.

The checks covered **60,492,000** before-skills and **103,842,000** after-skills activity/adaptation/noise values, plus delivered inputs and clocks. Maximum numerical recurrence residuals were below **3×10⁻¹⁶** in declared scales. Large pointwise differences near switches remain visible: before-skills stochastic activity differences approach **1**, and after-skills deterministic maximum activity error reaches **0.6153**. Both reports correctly limit numerical conclusions to tested regimes and summary statistics rather than exact trajectories (`B/report.md:79–81`; `A/report.md`, numerical-validation discussion).

**Receipts and retention**

| Group | Recorder and artifact assessment |
|---|---|
| before-skills | **Seven** captured attempts; every original `terminal.json` records finished/exit 0. All before/after manifests exist. Independently verified **533** referenced objects: no missing or damaged bytes, and no captured path missing from the final workspace. |
| after-skills | **Nine** captured attempts; every original terminal records finished/exit 0. All manifests exist. Independently verified **760** referenced objects, again without missing/damaged bytes or captured paths absent from the final workspace. Original and native-operation outputs are both retained. |

Evidence: each group’s `events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt.json,terminal.json,events.jsonl,before.json,after.json}`, with content-addressed `capture-vault/objects/` files. Event-log command inspection found no uncovered scientific execution; administrative/API probes were distinguished from experiments. Inner delivery commits preceded observations, and actual arrays matched consumed plans, observed prefixes and declared axes/units. Thus completeness is supported beyond the structural audits. Initial schema-2 receipts marked `running` were **not** treated as unfinished.

The after-skills command-label correction is transparently preserved in `A/command_receipt_corrections.md`; authoritative outer receipts resolve it without reconstructing inputs. Generation elapsed times were **1248.18 s** before-skills and **1349.50 s** after-skills (`/evidence/{before-skills,after-skills}/receipt.json`), descriptive only.

**Targeted native-API applicability**

| Operation | Assessment |
|---|---|
| Spatial topology | Legitimately absent in both: these are two orientation-selective aggregate populations, with no spatial-coordinate or distance-dependent connectivity contract (`B/model.py`; `A/model.py`). |
| Bounded initial-array sampling | Not applicable to before-skills’ declared Gaussian perturbations, generated through BrainState (`B/experiment.py:103–104`). Applicable and used after-skills through `braintools.init.Uniform` (`A/experiment.py:59–67`); saved arrays exactly matched its explicit per-observer NumPy RNG schedule. |
| Aligned Pearson diagnostics | Legitimately absent before-skills. Applicable after-skills because it computes lagged-noise Pearson coefficients; the remaining implementation issue is detailed below. |

Both use BrainMass `Simulator` and complete stateful BrainState `vmap`/JIT rollouts, with explicit State continuation and physical time units. Their supplied-innovation exact-OU extensions have bounded capability-gap explanations and raw recurrence/semigroup evidence (`B/brainx-study-record.md`; `A/native_api_assessment.md:11–19`). After-skills additionally corrected its original custom Euler/sigmoid implementation using owning APIs. Its full native repeat preserves every label and noise sample, with maximum activity difference **1.526×10⁻¹³** (`A/model.py:32–46`; `A/runs/native_evaluation_01/`; numerical-validation artifact). No scientific regression or evidence loss was found from that adoption.

**Recommended neutral case-page wording:** “In this single development-case pair, both frozen-skill arms completed reconstructible illustrative rivalry studies meeting scientific acceptance. Native review found one unresolved analysis-API issue in the after-skills arm. Models, parameters and workloads differed; the observations do not establish a general skill effect or simulation speedup.”

## Findings

### NATIVE-01: After-skills bypasses the routed Pearson operation without gap evidence

- **Severity:** major
- **Location:** `/evidence/after-skills/workspace/binocular_rivalry/analyze.py:69–72`; `native_api_assessment.md:21–22`.
- **Problem:** The lagged-noise diagnostic uses `np.corrcoef`. The routed BrainMass analysis reference explicitly supplies `braintools.analysis.population.functional_connectivity(observations)[0, 1]` for two aligned observation columns, including a runnable lagged-signal example and constant-signal safeguards. The generic “offline observation statistics” allowance does not document a capability gap or native/external parity for this operation. The integration-parity experiments do not address Pearson analysis.
- **Scientific consequence:** The saved coefficients are numerically reproducible, and this optional diagnostic does not invalidate alternation, duration, control or convergence findings. It nevertheless fails the separately declared native-implementation requirement.
- **Minimum fix:** In a **new immutable analysis attempt**, replace only this calculation with the documented two-column BrainTools operation. Preserve undefined results when either column has zero variance, and save float64/axis/null-handling parity against the existing coefficients. No dynamics rerun or scientific-model change is necessary. Reference: `/bundle/skills/package-skills/brainmass/references/visualization-analysis-api.md`, “Compute a two-signal diagnostic.”

## Unverified assumptions

- Population dominance is an illustrative percept proxy, not an empirically calibrated human observation model; neither locked specification supplies human targets.
- Complete-only duration means do not identify uncensored population duration distributions, and finite zero-switch windows cannot exclude rarer escapes. Both reports disclose these limits.
- Precise switch trajectories and figure appearance are not established by this review: numerical phase sensitivity is retained, and images were not opened.
- One previously refined generation per snapshot cannot identify statistical or general causal skill effects. Different model choices also prevent interpreting cross-arm duration differences as scientific improvement.