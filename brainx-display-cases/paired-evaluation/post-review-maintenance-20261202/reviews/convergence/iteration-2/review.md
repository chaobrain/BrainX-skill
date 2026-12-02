# BrainX iteration review

- **OUTCOME:** `PASS`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `ADVANCE_TO_VISUALIZATION`

## Good-enough reason

**Accept the combined bounded diagnostic component; M01 is closed.** The follow-up replaces—not merely justifies—the historical external OU integration with suitable native composition. Complete retained inputs reproduce the historical eta arrays within the frozen tolerance. This acceptance does not reverse the first refusal or alter either original study’s scientific/native judgments.

Paths below are relative to the maintenance directory.

- **Capability assessment:** `convergence-revision-2/CAPABILITY_GAP.md:5–28` names BrainTools OU/Wiener generators, stochastic and deterministic integrators, BrainMass OU/Simulator, and BrainState integration/randomness. It correctly distinguishes missing documented direct dW arguments from **available native composition**. Seed replay alone does not establish physical fine-to-coarse Wiener coupling. The historical `lfilter` is no longer described as necessary.

- **Native implementation:** `convergence-revision-2/workspace/native_inputs_v2.py:24–42,61–64` uses a custom OU Module with zero-initialized `HiddenState`, drift-only `brainstate.nn.exp_euler_step`, and explicitly supplied unit-aware diffusion increments. BrainMass `Simulator` owns initialization, transformed execution, monitoring, and timestamps. Population shape `(2,)` and `batch_size=6` preserve observer independence. This matches the supplied Simulator, State-lifecycle, integration, and BrainUnit references without rebuilding their machinery.

- **Independent complete-array verification:** Read-only numerical checks compared **all 50,400,000 eta values**, not a prefix:

  | dt | Steps | Maximum native–historical difference |
  |---|---:|---:|
  | 1 ms | 600,000 | 7.771561172376096e-16 |
  | 0.5 ms | 1,200,000 | 2.220446049250313e-16 |
  | 0.25 ms | 2,400,000 | 2.4702462297909733e-15 |

  All arrays are finite float64 with shape `(time,6,2)` and complete timestamps ending at **600 s**. Every observer’s maximum matches `workspace/native-validation-v2/checks.json`; every comparison passes the pre-execution **1e-12** tolerance. All coarse increments exactly equal the prescribed adjacent fine-increment sums. The complete fine array equals its historical source and independently reproduces all six declared seed streams. Native recurrence residuals, including initialization, are at most **5.56e-17**.

- **Units and floating-point limit:** The retained seconds/milliseconds witnesses independently reproduce eta differences ≤ **6.94e-18**, with identical timestamps and supplied increments. Equivalence is **tolerance-based, not bitwise**. As correctly stated in `CAPABILITY_GAP.md:38–46` and `REPORT.md:15`, this establishes input-boundary parity—not new Rivalry trajectory equivalence.

- **Freezing and capture:** Rehashed all **327 original manifest files** and **69 follow-up manifest files**, including all **144 original** and **21 new** captured objects: no missing, changed, or unlisted evidence files. All 16 original frozen sources and 44 protected 07/08 metadata files match. The first review was read verbatim and its retained copy is byte-identical. Before/after snapshots preserve the protocol, complete inputs, and successful source before execution. Retained commands execute only input preparation/validation; no Rivalry rerun or scientific parameter, threshold, window, or seed change appears.

- **Failures remain visible:** The three new attempts retain exits **0,1,0**. The failed attempt’s traceback corroborates NumPy-backed input indexing during Simulator tracing. The successful revision changes only backend conversion plus import/output-directory bookkeeping; it preserves the failed source and outputs. `CAPABILITY_GAP.md:50–52` appropriately qualifies the older failure: pre-execution infrastructure failure is corroborated, whereas the precise PID1 collision explanation remains inferred.

- **Scientific scope remains bounded:** The unchanged first-review findings stand: 07 morphology labels remain nonmonotone/unresolved. Six new 08 coupled paths support a small tested step effect; they establish neither general convergence nor unique attribution of the historical **72.998%** difference. Unfavorable results, censoring qualifications, and seed3002’s extra middle-grid switches remain disclosed.

Verification used streaming hashes, read-only memory maps, and in-memory arithmetic. No scratch files, scientific reruns, installed-package introspection, or image/PDF-page access were used.

## Findings

None.

## Unverified assumptions

- The external `convergence-full.zip` is not mounted here. Its 329 retained source/read-back records match available files, and the public ZIP verifies; the external ZIP bytes could not be independently rehashed.
- Current official API pages were not independently refetched; assessment used retained contract summaries, supplied skills/references, historical documentation, and captured native execution.
- General convergence, population coverage of small-sample intervals, and the precise historical collision cause remain unestablished.
- The requested backend model pin is not independently attestable through the available tools.