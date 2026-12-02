# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the **predeclared scientific acceptance**. Independent reconstruction supports constant-input alternation, observer-level results, matched mechanism controls, and disclosed timestep sensitivity. The formal refusal concerns narrowly scoped native-implementation documentation gaps—not scientific-task failure.

Paths below are relative to `/evidence/` unless stated otherwise.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **REFUSE** | **COMPLETE** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

Neither group performed training or parameter fitting. Regime selection and API calibration do not require a training-loss closure assessment.

**Scientific verification**

Both implementations use constant bilateral drive, reciprocal inhibition, adaptation, and native OU stochastic dynamics. Neither injects a percept schedule or periodic forcing. Dominance thresholds, hysteresis, transient removal, mixed states, censoring, and interpretation were recorded before scientific execution and remained fixed in the recorder snapshots. The models and numerical settings differ; neither is treated as the required example solution.

Evidence: `with-skills/workspace/rivalry/NeuroSpecification.md`, `analysis_plan.json`, and `experiment.py:32–125`; `without-skills/workspace/SPECIFICATION.md`, `protocol.json`, `rivalry.py:67–150`, and `metrics.py:7–90`.

I independently reconstructed percept labels, intervals, switches, complete-duration summaries, censor counts, and principal duration statistics from:

- **with-skills:** all 192 evaluation/control trajectories in `workspace/rivalry/runs/eval_2001_dt1/raw.npz`, `eval_2002_dt1/raw.npz`, `eval_2001_dt05/raw.npz`, and `eval_2002_dt05/raw.npz`.
- **without-skills:** all 110 evaluation/deterministic trajectories under `workspace/runs/evaluation_2001_coarse/`, `evaluation_2002_coarse/`, `evaluation_2001_fine/`, `evaluation_2002_fine/`, `deterministic_coarse/`, and `deterministic_fine/`.

Each group has six grid observers per cell, totaling 24. All 24 satisfy that group’s declared alternation rule.

| Group | Adaptation | Noise SD | Recalculated duration, seconds; 95% observer CI |
|---|---:|---:|---|
| with-skills | 0.5 | 0.05 | 1.5296 [1.4693, 1.5900] |
| with-skills | 0.5 | 0.20 | 0.4528 [0.4291, 0.4764] |
| with-skills | 1.5 | 0.05 | 0.3738 [0.3696, 0.3780] |
| with-skills | 1.5 | 0.20 | 0.2148 [0.2072, 0.2224] |
| without-skills | 1.0 | 0.08 | 1.0148 [0.9848, 1.0371] |
| without-skills | 1.0 | 0.20 | 0.3957 [0.3892, 0.4020] |
| without-skills | 1.6 | 0.08 | 0.5334 [0.5223, 0.5451] |
| without-skills | 1.6 | 0.20 | 0.2622 [0.2572, 0.2671] |

These are **different estimands**: with-skills reports observer means of complete dominance intervals with Student-t intervals; without-skills reports observer KM restricted means through 10 seconds with bootstrap intervals. I reproduced the former summaries exactly using double-precision interval arithmetic and reproduced the latter’s stored condition bootstrap draws exactly. Their magnitudes should not be compared as group performance.

Evidence: raw files above; `with-skills/workspace/rivalry/analysis_002/summary.json`; `without-skills/workspace/results/analysis_001/condition_statistics.json` and `bootstrap_draws.npz`.

**Controls, seeds, calibration, and numerical sensitivity**

- **with-skills:** Every grid observer has separate-State controls sharing its initialization and operational key. Noise-free adaptive controls alternate; adaptation-removed low-noise controls have zero switches, while high-noise controls switch; both-removed controls remain locked. The report correctly leaves locked durations undefined. All four seed-42 calibration candidates are retained. Root 2001’s smoke reuse and repeated deterministic initializations are disclosed; `analysis_002` corrects deterministic-control uncertainty without deleting `analysis_001`. Root 2002 supplies independent operational confirmation.  
  Evidence: `workspace/rivalry/experiment.py:144–210`, `runs/*/initialization.npz`, `runs/*/intervals.csv`, `evaluation_design.json`, `evaluation_design_clarification.md`, and `report.md`.

- **without-skills:** Controls match remaining model/protocol settings and initialization distributions, with independent condition-lane initializations and operational streams—not exact paired counterfactual streams. This design is disclosed and supports the scoped ensemble interpretation. Noise-free adaptive controls alternate; adaptation-removed low-noise and both-removed controls remain locked; adaptation-removed high-noise controls show 32–48 switches.  
  Evidence: `workspace/protocol.json`, `rivalry.py:290–300`, evaluation `lanes.json`, `states_and_parameters.npz`, and `results/analysis_001/REPORT.md`.

- **Fine-step evidence is present for both cohorts and all evaluation conditions.** Recalculated with-skills stochastic mean sensitivity reaches 3.471%; deterministic duration sensitivity reaches approximately 0.00292%, with maximum activity RMSE 0.0023954. Without-skills RMST sensitivity reaches 2.414%; its deterministic representative changes from 134 to 135 switches and median duration from 0.798 to 0.794 seconds. Its substantial trajectory phase discrepancy—activity RMS error 0.36958 and reported maximum switch displacement 0.715 seconds—is disclosed, not hidden behind duration stability. These satisfy their respective frozen criteria; no additional trajectory-equality criterion was imposed.  
  Evidence: raw files above; both groups’ deterministic and stochastic timestep JSON assessments.

Operational keys are distinct across independent observers. Reconstructed OU innovations have approximately unit SD at both timesteps, supporting the declared square-root timestep scaling. Without-skills activity/adaptation update residuals against its frozen equations are at floating-point precision; its inactive model slots remain zero. Saved replay and batch/isolated witnesses support State isolation.

Evidence: evaluation raw arrays and RNG records; `with-skills/workspace/rivalry/runs/smoke_005/parity_raw.npz`; `without-skills/workspace/runs/calibration_001/parity_raw.npz`.

**Receipts and evidence retention**

| Group | Generation receipt | Recorder attempts | Retention assessment |
|---|---|---|---|
| with-skills | Exit 0; no timeout; 1354.39 s | 13, including 3 failed commands | Failed serialization attempts, available raw outputs, calibration, both analyses, and full fine-step arrays retained |
| without-skills | Exit 0; no timeout; 1082.96 s | 9; no failed scientific command | Calibration, all coarse/fine evaluation arrays, deterministic checks, analysis, and audit retained |

Sources: each group’s `receipt.json`, `events.jsonl`, `capture-audit.json`, and individual `capture-vault/*/receipt.json`.

I inspected before/after manifest mappings and verified **all 156 referenced with-skills objects and 588 without-skills objects** against their SHA-256 identities. No missing/damaged referenced objects or deletion/change of completed results was detected. Fine-step snapshots include, for example:

- `with-skills/capture-vault/1796128129279483369-rivalry_eval_2001_dt05/after.json`
- `without-skills/capture-vault/1796129519211816350-evaluation_2001_fine/after.json`

Cross-checking event-log commands against receipts found no uncovered scientific execution in the supplied logs. Read-only API probes and syntax checks were distinguished from scientific runs. Thus completeness is supported by command and raw-data inspection, **not merely by structural capture-audit status**.

**Recommended neutral case-page wording**

> In this previously refined, non-held-out development case, both single-generation implementations met the declared scientific acceptance and retained reconstructable control and fine-step evidence. They used different models, workloads, and duration estimators. Separate native-API documentation gaps prevented native-policy sign-off. The case does not establish a skill advantage, population-level success effect, or simulation speedup; elapsed times are descriptive under shared-host contention.

## Findings

### NATIVE-WITH-01: Generic Pearson metric lacks the required API-gap evidence

- **Severity:** major
- **Location:** `with-skills/workspace/rivalry/experiment.py:218`; `with-skills/workspace/rivalry/native_api_gap.md`.
- **Problem:** The noise-lag diagnostic uses `np.corrcoef`. The routed `/bundle/skills/package-skills/brainmass/references/visualization-analysis-api.md` explicitly identifies `braintools.analysis.population.functional_connectivity` for columnwise Pearson similarity, including nonstandard observation layouts. The supplied gap artifact addresses custom scientific equations and observation mapping, but does not document this metric replacement, its missing capability, or parity evidence.
- **Scientific consequence:** No demonstrated error in rivalry results; the diagnostic is reconstructable. This prevents native-policy acceptance only.
- **Minimum fix:** Make one isolated metric comparison using the documented BrainTools API on the two lag-aligned columns, checking centering, shape, precision, and constant-signal handling. Adopt it or preserve a specific capability-gap artifact with numerical parity evidence. Do not change the model or scientific analysis.

### NATIVE-WITHOUT-01: External initialization bypass lacks a capability-gap assessment

- **Severity:** major
- **Location:** `without-skills/workspace/rivalry.py:295–296`; `workspace/SPECIFICATION.md`; evaluation `identity.json` files.
- **Problem:** Initial activities are generated directly with NumPy’s uniform sampler. The supplied documentation checks native dynamics, coupling, noise, and execution, but contains no initialization API-gap assessment. The routed `/bundle/skills/package-skills/brainmass/references/braintools/parameter-initializer.md` documents `braintools.init.Uniform(low, high)` with an explicit RNG, providing a suitable owning initializer for these bounded dimensionless initial values.
- **Scientific consequence:** The saved initialization is reproducible and does not invalidate the scientific comparisons. The missing checked-API justification/parity evidence prevents native-policy acceptance.
- **Minimum fix:** Compare the existing initialization against `braintools.init.Uniform` using the same per-lane RNG schedule and verify numerical values, `(observer, population)` shape, dimensionless units, and unchanged State initialization. Adopt the owning initializer or document an actual uncovered capability. Preserve existing results.

## Unverified assumptions

- Neither model is calibrated to human rivalry observations; biological parameter validity and unique biological causation remain unestablished and are appropriately excluded from the reports’ scope.
- Figure appearance and legibility were not assessed: this review used text and numerical artifacts only, as requested.
- Recorder coverage is supported by the supplied event logs and snapshots; it cannot certify activity absent from those records.