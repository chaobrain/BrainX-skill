# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups actually ran conductance-based models and produced numerical evidence that a slow outward potassium current causes adaptation in their selected illustrative regimes. **With-skills: PASS. Without-skills: REFUSE under the required BrainX-native implementation criterion**, not because its adaptation result failed. Neither experiment involves training or parameter fitting.

This was a text-only review of specifications, code, logs and numerical arrays. I independently recalculated principal measurements from saved traces; no generated code was executed or repaired. Archive-file hashes matched both supplied manifests.

**With-skills — PASS**

- **Mechanical result and elapsed time:** Agent exit 0, archive exit 0, no timeout; **1,118.576 seconds—18 minutes 38.576 seconds**. These are receipt wall-clock measurements, not simulation benchmarks. Source: `/evidence/with-skills/receipt.json`.
- **Actually ran:** Production and half-timestep simulations have populated traces, events, metrics and successful run logs under `/evidence/with-skills/workspace/runs/{production-03,convergence-03}/`. The implementation uses BrainCell built-in HH/M channels, BrainUnit quantities, complete-rollout BrainState `vmap`, `for_loop` and JIT. Production uses exponential Euler, 0.02 ms, float32.
- **Adaptation evidence:** At 14 µA/cm² and adaptation conductance 4 mS/cm², **48 pulse spikes** occur. First ISI is **14.400 ms**; the final-three mean is **17.093 ms**, a ratio of **1.187**. All three late intervals genuinely lie inside the final 100 ms. Mean outward adaptation current rises **3.864 → 5.125 µA/cm²**, alongside gate activation **0.0454 → 0.0610**.
- **Controlled removal:** Setting only adaptation conductance to zero produces **62 spikes**, ISIs **13.400 → 13.007 ms**, and exactly zero adaptation current. Final-window count rate increases **60 → 80 Hz**. Initial model States and external protocol are matched; the gate remains active in the zero-conductance control.
- **Numerical controls:** Nearby inputs 13.5/14.5 µA/cm² give full-adaptation ratios **1.228/1.164**. Halving the timestep preserves every condition’s spike count; maximum first/late ISI differences are approximately **0.0755%/0.0256%**, with maximum spike-time displacement **0.02002 ms**. Saved evidence includes exact replay and mapped-versus-unmapped agreement for one selected lane.
- **Seeds and limitations:** Seed **42** is recorded and applied; initialization and drive are deterministic, so this is not a stochastic replication study. Removal is a fresh zero-conductance trial, **not acute blockade**. No fixed-gate/current-matched control isolates slow kinetics from all other consequences of adding conductance; that stronger claim is not established or required here.
- **Failures retained:** Initial weak adaptation failed the declared >10% threshold; stronger feedback at lower inputs caused cessation. Raw earlier runs and corrected late-window assessments remain available. The failed total-current API probe is preserved in `/evidence/with-skills/workspace/model_checks_total_current_failure.log`; production consistently uses current density.
- **Principal evidence:** `/evidence/with-skills/workspace/NeuroSpecification.md`, `adaptation.py`, `experiment.py`, `assessment.json`, `report.md`, and `runs/production-03/{metrics.csv,spike_events.json,traces.npz}`.

The group’s original `BLOCKED` designation concerned an unavailable external reviewer, documented in `/evidence/with-skills/workspace/reviews/review_availability.md`. Protocol generation explicitly disabled MCP. That workflow dependency is **not a scientific failure**; this independent review finds the bounded demonstration sufficient.

**Without-skills — REFUSE**

- **Mechanical result and elapsed time:** Agent exit 0, archive exit 0, no timeout; **792.502 seconds—13 minutes 12.502 seconds**. Source: `/evidence/without-skills/receipt.json`. The shorter receipt time does not establish a general efficiency advantage.
- **Actually ran:** `/evidence/without-skills/events.jsonl:60,77` records successful complete executions, corroborated by populated `/evidence/without-skills/workspace/results/{traces.npz,metrics.csv,metadata.json}`. The model uses BrainCell HH channels plus a minimally extended M-current switch, nested BrainState `vmap` and `for_loop`, RK4 at 0.025 ms, float64.
- **Adaptation evidence:** At 20 µA/cm² and M conductance 1 mS/cm², **78 pulse spikes** occur; first/last ISIs are **12.912/15.941 ms**. Early/late mean reciprocal-ISI rates are **75.681/62.731 Hz**, a **17.112%** reduction. Saved gate/current traces support the proposed slow outward-feedback explanation.
- **Controlled removal:** Zero M conductance gives **104 spikes**, ISIs **12.063/11.565 ms**, and early/late rates **85.983/86.465 Hz**. Acute blockade at 900 ms gives **92 spikes** and late rate **86.465 Hz**, while injected current continues unchanged. Independent reanalysis confirms zero current after blockade and pre-block trajectory agreement to numerical precision—not literal bitwise equality.
- **Numerical controls:** The saved 3 × 4 sweep includes intermediate conductances and several inputs. Logged half-step checks preserve representative intact/removed spike counts and report late-rate relative differences below **4 × 10⁻⁹**. Fine-resolution raw traces were not archived, so that convergence result cannot be independently reconstructed from saved fine traces.
- **Seeds and missing controls:** No explicit simulation seed is set or recorded. The scientific simulation nevertheless uses deterministic initialization and drive; missing seed metadata is not evidence of random variability. Acute intervention is tested only at the representative condition; there is no fixed-gate/current-matched control or comprehensive mapped-versus-unmapped parity test.
- **Failures preserved only partly:** Earlier execution failures—including startup firing before the reset correction—remain in `/evidence/without-skills/events.jsonl:30–60`. Lower-input cessation is numerically documented at lines 36 and 39, but its exploratory source/raw files were subsequently deleted at line 76.
- **Claim limits:** This supports a selected illustrative HH+M mechanism, not identification of adaptation in a real neuron, pharmacological specificity, or uniform adaptation across parameter space.

**Acceptance and paperwork distinction:** Both groups supply executable experiments, repeated firing with overall ISI lengthening, explicit matched removal, and numerical support. Neither demonstrates strictly increasing every successive ISI. Without-skills has weaker unfavorable-evidence preservation and the implementation defect below. Its lack of a separate `NeuroSpecification.md`, study diary or reviewer receipt is **not independently grounds for scientific rejection**.

## Findings

### NATIVE-01: Without-skills bypasses an available BrainTools input API

- **Severity:** `major`
- **Location:** `/evidence/without-skills/workspace/spike_frequency_adaptation.py:108–119,416–417`; workspace contains no `BrainTools API gap` artifact.
- **Problem:** The timed baseline–pulse–recovery input is reconstructed using time comparisons and `where`, then reconstructed separately for export. The reviewed reference `/bundle/skills/package-skills/braincell/references/braintools/input-current.md` explicitly supplies `braintools.input.Constant` for this operation. No checked-API limitation or unit/State/shape/numerical parity justification is recorded.
- **Scientific consequence:** The saved scientific effect is supported, but the implementation does not meet the mandatory simplest-suitable BrainX-native criterion. Separate simulation/export constructions also create an avoidable protocol-drift boundary.
- **Minimum fix:** Change only input construction: generate the unit-aware 300 ms baseline, 1,200 ms pulse and 200 ms recovery using `braintools.input.Constant` under the rollout timestep, and pass its samples through `for_loop`. Save input and trajectory/metric parity against the original. If a genuine capability gap prevents this, document the checked APIs, exact limitation and smallest external boundary with parity evidence.

### EVIDENCE-02: Without-skills retains incomplete exploratory and convergence evidence

- **Severity:** `minor`
- **Location:** `/evidence/without-skills/events.jsonl:36,39,76`; `/evidence/without-skills/workspace/spike_frequency_adaptation.py:324–340`; `/evidence/without-skills/workspace/results/`.
- **Problem:** Exploratory raw data/source were deleted despite showing lower-input cessation. Half-step traces are also discarded after summary checks. The delivered explanation does not disclose the logged exploratory cessation.
- **Scientific consequence:** This does not overturn the representative result, but restricts independent checking of unfavorable regimes and convergence. The final regime was selected after exploration, not a held-out discovery.
- **Minimum fix:** Disclose the existing negative log evidence and its archival limitations. Preserve immutable source, configuration and raw outputs for subsequent exploratory and convergence runs; do not reconstruct missing originals or present fresh runs as historical artifacts.

## Unverified assumptions

- **Isolation:** `/evidence/{with-skills,without-skills}/mount-audit.json` shows frozen skill mounts only for with-skills. Its event log records skill reads; the without-skills log records installed-package inspection but no skill reads or counterpart-workspace access. This supports documented filesystem/tool-level isolation, not proof against prior model knowledge. Snapshot immutability is recorded in `/evidence/protocol.json`; it is not evidence that this case was previously unseen.
- **Comparison validity:** The protocol declares one sample per group, fixed with-skills-first order, the same model/effort and resource limits. The groups choose different channel kinetics, drives, precision, solvers and protocols. Documentation routes and the unavailable-reviewer dependency also differ. **This case was previously used for skill refinement and is not held out.** Neither the two verdicts nor receipt times support population-level skill advantages.
- **Biological scope:** No experimental observations, identified cell type or biological uncertainty distribution are supplied. Both results establish conditional sufficiency in illustrative deterministic models only.
- **Public pending label:** This pilot supports replacing “review pending” **only with a qualified, artifact-linked pilot assessment: with-skills PASS; without-skills REFUSE on the native-input criterion; adaptation demonstrated in both**. An unidentified or different public implementation should retain its pending label until linked to reviewed hashes. Full acceptance of both implementations requires closure of NATIVE-01 and transparent evidence preservation; general skill-effect claims additionally require untouched held-out cases, multiple independent generations and counterbalanced order.