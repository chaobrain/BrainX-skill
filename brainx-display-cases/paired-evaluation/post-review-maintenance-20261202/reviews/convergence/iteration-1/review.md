# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

The raw evidence independently reproduces the bounded numerical diagnosis. Refusal concerns one missing capability-gap assessment for the **new external OU-input generator**, not demonstrated numerical corruption. Original scientific judgments, native-policy findings, and verdicts remain unchanged.

Paths below are relative to the supplied `convergence/` directory.

**Verification evidence**

- **Provenance and freezing:** All **327 manifest-listed files**, including **144 captured objects**, match their hashes; manifest coverage is complete. All **16 frozen sources** match their retained originals. The unchanged protocol appears in pre-execution manifests before the witness and dependent simulations. Seeds, three timesteps, 600-second duration, and 120-second prefix were already fixed. Twenty protected original review/status/measurement files also match the maintenance baseline.
- **07 original reconstruction:** Independently reconstructed crossing times and distal recruitment from all **36 original spike datasets**. The original comparison remains **0/12** timing passes; the finer comparison gives **12/12**. Adjacent-shift ratios reproduce **1.529–2.449**, mean **1.953**—not continuum-error estimates.
- **07 added lanes:** Independently reproduced the four new lanes’ arrival and route observations. Eight initial-State fields and twelve topology arrays match across resolutions. Actual pulses preserve **4.8 pC**, with no subsequent drive; patch spikes remain zero. All eight adjacent comparisons satisfy the original distal timing/recruitment tolerances.
- **07 label explanation:** Wake-delay margins relative to the frozen 2-ms threshold are **[3.0, −1.6, 3.1] ms** for seed42 and **[3.4, −1.1, −1.95] ms** for seed2002. Both route orders and simultaneous flank activity persist. Seed42’s control wake arrival changes **77.6→83.6→79.4 ms**, explaining why the relative-delay predicate is nonmonotone. These observations do not establish converged morphology labels.
- **08 adaptation and coupling:** Full old-eta replay reproduces activity, adaptation, noise, and timestamps exactly for **six observers at both old timesteps**. Independently checked the public-API witness and every saved coupled-OU transition: exponential drift is preserved, coarse Wiener increments are sums of adjacent fine increments, and initial noise is zero. All six complete saved RNG streams reproduce their declared seeds.
- **08 complete records:** Verified full **600,000/1,200,000/2,400,000-step**, float64 trajectories ending at 600 seconds. Saved noise equals supplied forcing exactly. Rate/adaptation equations close within **2.22×10⁻¹⁶**, including transitions from the original initial activities and zero adaptation.
- **08 observations:** Independently reconstructed all **36 observer/window summaries** and their dominance, mixed, switch, and censor records. Equal-observer completed-duration means reproduce:

  | Window | 1 ms | 0.5 ms | 0.25 ms |
  |---|---:|---:|---:|
  | 120-second prefix | 20.942 s | 20.346 s | 20.943 s |
  | 600-second record | 19.236 s | 19.039 s | 19.236 s |

  Observer-level t intervals also reproduce. Alternation is **5/6** throughout the prefix and **6/6** throughout the longer window. Seed3002’s extra two middle-grid switches remain disclosed.
- **Retention and interpretation:** Independently reproduced the old **72.998%** duration difference, with only four versus five defined observer means. The new results neither erase that evidence nor identify its unique cause. Seven attempts completed successfully; the eighth retains its incomplete receipt. Missing pre-command snapshot/log artifacts and `frozen/capture.py:53–55` support infrastructure-before-execution classification, not completed scientific delivery.

No original simulations were rerun, repository files modified, or images opened.

## Findings

### M01: New external OU-input integration lacks the required capability-gap assessment

- **Severity:** major
- **Location:** `workspace/diagnostics.py:89–112`; `adapter-manifest.json:3`.
- **Problem:** Production eta inputs are integrated using `scipy.signal.lfilter`. The supplied artifacts establish numerical parity but contain no **BrainTools API gap** assessment naming checked input/integration APIs, their exact missing capability, and why the external filtering boundary is necessary. Calling this a serialization boundary does not itself justify replacing stochastic-input integration.
- **Scientific consequence:** No numerical defect was found. However, the maintenance implementation cannot yet be certified as the smallest suitable BrainX-native implementation under the mandatory review criteria. This finding does not amend either original study’s native verdict.
- **Minimum fix:** Add the capability-gap assessment for externally supplied, fine-to-coarse-coupled Wiener increments. Document checked APIs and distinguish their limitations from the verified `brainmass.OUProcess` and `brainstate.nn.exp_euler_step` contracts. Reference the existing law-witness, replay, unit/shape/State conventions, and coupling evidence. If a suitable native API exists, change only this boundary and validate parity in a new retained attempt; do not retune the model.

## Unverified assumptions

- Six new paths, one parameter point, and finite observation windows do not establish general convergence or uniquely explain the old 73% difference.
- Completed-only durations remain censoring-sensitive; nominal small-sample t intervals do not establish their population coverage.
- The precise PID1 temporary-file collision is reported but lacks an independently retained original traceback; the broader pre-execution infrastructure classification is corroborated.
- The requested MCP model pin was not independently attestable through the available tools.