# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups satisfy the predeclared scientific acceptance. Independent recalculation supports internally generated alpha and its suppression after the matched 20% inhibitory-gain reduction. The formal refusal concerns an undocumented native-API boundary in **without-skills**, not scientific failure or missing simulation evidence.

Paths below are relative to `/evidence/`.

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| with-skills | **PASS** | **PASS** | **COMPLETE** |
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |

**Scientific verification.** Both implementations use `brainmass.JansenRitStep`, constant tonic input, native RK4 and the interpretable `eeg() = E − I` population-voltage proxy. Only inhibitory gain changes, from 22 to 17.6 mV. Complete six-State initialization is matched across baseline, intervention and independently executed no-change lanes. Recalculation confirmed finite trajectories, exact EEG-observation identity and bit-identical no-change controls in every State.

Evidence: `with-skills/workspace/experiment.py:51–80,226–284`, its evaluation `conditions.json` and `raw.npz`; `without-skills/workspace/experiment.py:67–118,209–252` and `runs/evaluation_001/evaluation_raw.npz`.

I reconstructed Welch spectra directly from the raw EEG arrays, then recomputed powers, RMS, amplitude and mean using **each group’s own frozen definitions**. Representative seed-42 results are:

| Group / condition | Peak (Hz) | Alpha power (mV²) | Relative alpha | AC RMS (mV) | Peak-to-peak (mV) | Mean (mV) |
|---|---:|---:|---:|---:|---:|---:|
| with-skills baseline | 10.5 | 0.86093036 | 99.8550% | 0.92844896 | 2.63973069 | 7.10830952 |
| with-skills weakened | Undefined | 2.50282×10⁻²⁶ | Undefined | 1.59754×10⁻¹³ | 3.97904×10⁻¹³ | 7.76525697 |
| without-skills baseline | 10.5 | 0.76776267 | 99.8400% | 0.87728106 | 2.52841944 | 7.04126165 |
| without-skills weakened | Undefined | 1.27019×10⁻¹⁷ | Undefined | 4.19216×10⁻⁸ | 1.02832×10⁻⁶ | 7.69550293 |

The weakened signals are below their respective predeclared RMS and power floors. Neither report interprets their residual argmax bin as a meaningful frequency.

For evaluation spectra, maximum absolute reconstruction discrepancies were approximately **1.22×10⁻¹⁴** and **1.40×10⁻¹⁴ mV²/Hz**, respectively; band-power discrepancies were below **6.3×10⁻¹⁵ mV²**. RMS, means and peak-to-peak amplitudes reproduced the saved metrics.

Evidence: each workspace’s `protocol.json`; with-skills `runs/03-evaluation-2001/{raw.npz,spectra.npz,metrics.json}`; without-skills `runs/evaluation_001/{evaluation_raw.npz,evaluation_spectra.npz,evaluation_metrics.json}`.

**Calibration, seeds and numerical validation.**

- **with-skills:** Baseline-only calibration retained all three candidates: 120 Hz produced a dominant 2.5 Hz rhythm, 90 Hz settled below floor, and 150 Hz passed across seeds 42/43/44. The lock precedes intervention execution. Evaluation labels 2001/2002 are correctly disclosed as deterministic repetitions; their arrays are identical, not independent stochastic evidence. Sources and protocol remained unchanged. Evidence: `workspace/calibration-lock.md`, `runs/02-calibration/{raw.npz,selection.json}`, `runs/05-evaluation-2002/raw.npz`, and `events.jsonl:57–75`.
- **without-skills:** Retained baseline candidates were 120/100/140 Hz; only 140 Hz passed the frozen alpha and stationarity criteria. Seeds 2001/2002 supply additional initial conditions excluded from calibration. The evaluation lock contains source/protocol hashes and precedes intervention execution. Evidence: `runs/calibration_001/{calibration_raw.npz,selection.json}`, `runs/freeze_001/evaluation_lock.json`, `runs/evaluation_001/evaluation_raw.npz`, and `events.jsonl:34–43`.
- Both retain complete representative baseline/intervention runs at **0.05 ms**, restarted from identical saved initial States. Fine/coarse timestamps align exactly. Recomputed baseline RMS relative errors were **3.84×10⁻⁷ / 6.91×10⁻⁹**, alpha-power relative errors **8.34×10⁻¹¹ / 2.54×10⁻⁸**, and normalized aligned-waveform errors **2.28×10⁻⁸ / 4.45×10⁻⁸**, for with/without-skills. Both weakened signals remain below floor. Evidence: with-skills `runs/04-half-timestep/raw.npz`; without-skills `runs/evaluation_001/fine_raw.npz`; their saved fine-check artifacts.

These are forward simulations with baseline regime selection, not training or parameter fitting. Loss closure and optimization adequacy therefore do not apply.

**Native implementation.** Both preserve physical units and State-aware execution through BrainMass `Simulator` and BrainState transforms. With-skills constructs complete independent simulations inside `vmap`, uses native initializers and retains scalar/mapped/loop parity witnesses. Its host band reduction is supported by an explicit capability-gap artifact and recorded comparison against `braintools.analysis.spectral.band_power`. That API’s periodic-Hann, segment-detrended estimator does not reproduce the frozen symmetric-Hann definition. The late API discovery is disclosed, and the completed evidence closes that boundary without changing results.

Evidence: `with-skills/workspace/api-gaps.md`, `experiment.py:51–110`, `runs/01-smoke/{state_contract.json,native_parity_raw.npz}`, and `runs/08-native-metric-check/{parity.json,reference_PSDs.npz}`. The unresolved without-skills boundary is detailed below.

**Receipts and retention.**

| Group | Generation elapsed time | Captured attempts | Failed captured commands | Verified vault objects |
|---|---:|---:|---:|---:|
| with-skills | 1,399.75 s | 9 | 1 | 114 |
| without-skills | 737.22 s | 8 | 1 | 60 |

Both outer receipts report exit code 0 and no timeout. I cross-checked scientific commands in both event logs against capture receipts; no unrecorded scientific execution was identified. Read-only probes and syntax checks were distinguishable from experiments. All content-addressed objects passed SHA-256 verification. Across every before/after capture boundary, no previously captured run file was changed or removed; final run files match their captured objects.

Fine-step and unfavorable calibration arrays are present **both** in final workspaces and immutable vault snapshots:

- with-skills: `capture-vault/1796121519741404336-half_timestep_01/after.json` maps the full fine arrays to object `0467085c83c5b13126a2cda359ea2ba89d5e96a1f53c167a5880a01a8b36ce0d`.
- without-skills: `capture-vault/1796122774220294643-evaluation_001/after.json` maps them to object `ec59e8194783ea4d405edc921e941fdac70682da88a318b1e7729ced0f78625f`.

The failed with-skills plotting call and without-skills Boolean-export failure remain preserved, with corrections in new directories. The latter’s premature `completed.json` is explicitly superseded by its failed recorder receipt. A later report also corrects scalar/vectorized derivative-State equality to floating-point agreement. These are disclosed reporting failures, not discarded scientific failures.

Evidence: both `receipt.json`, `capture-audit.json`, `events.jsonl` and capture manifests; with-skills `*-assessment_01/stderr.txt` and `workspace/assessment-correction.md`; without-skills `*-report_001/{receipt.json,stderr.txt}`, `workspace/README.md`, and `runs/report_003/metadata.json`.

**Recommended neutral case-page wording:**

> In this single paired development case, both groups generated internally sustained 10.5 Hz alpha in illustrative cortical population models and found that a matched 20% inhibitory-gain reduction suppressed the oscillatory component below their declared floors. Controls and retained half-timestep arrays support both scientific results. Scientific evidence was complete; one group retained an unresolved native-API documentation requirement. The groups used different calibrated operating points and analysis protocols. Their elapsed times describe generation workloads, not simulation speedups or general skill effects.

## Findings

### NATIVE-01: Without-skills lacks the required band-power capability-gap assessment

- **Severity:** major
- **Location:** `without-skills/workspace/experiment.py:122–154`; `without-skills/workspace/runs/freeze_001/native_api_record.json`.
- **Problem:** Band powers use NumPy trapezoidal reductions, but the native-API record declares that no capability gap required a replacement. It does not assess `braintools.analysis.spectral.band_power`, document its incompatibility with the frozen estimator/reference-band contract, or retain the corresponding owning-API comparison. Existing SciPy-versus-native PSD parity validates the spectrum, not this missing capability assessment. The checked API contract is retained at `with-skills/workspace/references/band_power.txt`; the review’s routed BrainTools metric reference also explicitly routes band-power decisions to the analysis API.
- **Scientific consequence:** No numerical scientific defect was detected: independent reconstruction supports the reported powers and effect. This is a **native-implementation policy failure only**, not a scientific-task failure or missing raw-evidence finding.
- **Minimum fix:** Preserve the completed experiments and frozen definitions. Add the required compact capability-gap artifact covering checked APIs, exact missing controls, smallest host boundary, units, State and shapes; retain a new recorded contract/parity witness. Do not silently substitute an estimator with different windowing or detrending.

## Unverified assumptions

- Biological and scalp-EEG generalization remains unverified: neither group supplies empirical recordings, anatomy or a calibrated lead field. Both appropriately restrict claims to an illustrative population-voltage proxy; see their protocols and final reports.
- Three or five nearby initial conditions do not establish broad regime robustness or population uncertainty. The preserved calibration failures demonstrate operating-point dependence.
- Figure appearance was not visually assessed: this review used text, plotting source and numerical arrays only.
- These are previously refined, non-held-out development cases with one generation per group. No population-level skill effect or timing advantage is established by `/evidence/protocol.json` and the two receipts.