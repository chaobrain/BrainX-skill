# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

Both groups support the scoped illustrative scientific task, including disclosed unsuccessful and numerically sensitive regimes. The formal refusal concerns an undocumented external implementation boundary in **without-skills**, not failure of its spiking-wave evidence. Neither study performs training or parameter fitting.

### Independent case dimensions

| Group | SCIENTIFIC_TASK | NATIVE_IMPLEMENTATION | EVIDENCE_COMPLETENESS |
|---|---|---|---|
| without-skills | **PASS** | **REFUSE** | **COMPLETE** |
| with-skills | **PASS** | **PASS** | **COMPLETE** |

**Separate formal policy verdicts:** without-skills — `REFUSE`; with-skills — `PASS`.

The acceptance boundary was taken from `/prompt/prompt.md`, `/evidence/common-instructions.txt`, and `/evidence/protocol.json`. No biological realism, preferred effect direction, continuous phase boundary, or additional convergence threshold was imposed.

### Independently reconstructed scientific evidence

**without-skills.** From `/evidence/without-skills/workspace/wave_experiment/runs/*/activity.npz` and `events_and_parameters.npz`, I reconstructed arrivals, distal recruitment, column coverage/order, patch silence, and local connected-component splitting.

- The seed-42 baseline reaches the distal region at **70.8 ms** and **77.0 ms** for inhibition 0.3 and 1.0, respectively, after the spark ends at 3 ms.
- The 1 mm patch satisfies the declared bending and local two-branch predicates at both inhibition settings across three initial conditions and both timesteps.
- Patch spike counts and event-array reconstruction discrepancies are **zero**. Outside-patch spikes match their controls through the earliest baseline patch spike across either population. Saved adjacency exactly matches the specified geometric neighborhoods.
- Raw half-step evidence contains genuine unfavorable sensitivity: baseline arrival changes by as much as **15.4 ms**; strong-inhibition and largest-patch outcomes vary. These limitations are disclosed rather than presented as convergence or a stable critical radius.

The retained metrics agree with independent reconstruction. The core three-radius × three-inhibition subset satisfies the minimum map requirement; the additional large-radius cases expose a classifier limitation and are conservatively reported as uncertain. See `results_002/report.md`, `robustness.json`, and finding P01.

**with-skills.** From `/evidence/with-skills/workspace/runs/evaluation_{coarse,fine}_01/activity.npz`, I reconstructed the spatial-window reductions and categorical outcomes.

- At inhibition 1.0, seed 42, coarse-step baseline band arrivals are **4.6, 14.9, 24.9, 35.0, 45.2 ms**; distal arrival is **44.3 ms**.
- The 0.60 mm patch supports the frozen operational splitting/rejoining predicate. The 1.35 mm patch has zero distal recruitment and terminal silence at inhibition 1.0, while its matched baseline crosses.
- All **27** seed-expanded map labels agree between 0.10 and 0.05 ms; maximum distal-arrival difference is **1.2 ms**. All saved regional count curves reconstruct exactly.
- Patch spikes, causal-prefix discrepancies, and spikes in all six no-spark controls are **zero**.
- The small-patch distal-delay sign changes with timestep; the report correctly declines a robust slowing claim.

Evidence: `frozen_rules.json`, `runs/assessment_01/*metrics.json`, `robustness.json`, and `report.md`. The high-inhibition cells correctly identify absent baseline propagation rather than obstacle-caused extinction.

The native composition is justified in `brainx-study-record.md`: public BrainSpike neuron/synapse bases implement the declared clamp and dynamics; BrainEvent owns sparse communication; BrainState maps complete transitions and owns time evolution; BrainUnit quantities remain intact. Independent checks reproduce the retained analytic membrane error (**4.26×10⁻¹⁴ mV**), synaptic-decay error (**1.78×10⁻¹⁵ pA**), and zero mapped/singleton output and final-State discrepancies (`runs/mechanics_01/*.npz`). No unsupported NEST-equivalence claim is needed.

### Receipts and evidence retention

| Group | Generation receipt | Recorded attempts | Referenced vault objects independently hash-verified |
|---|---|---:|---:|
| without-skills | Exit 0; no timeout; **964.97 s** | 15, all exit 0 | 124 |
| with-skills | Exit 0; no timeout; **1365.10 s** | 10, all exit 0 | 117 |

Sources: each group’s `receipt.json`, `events.jsonl`, `capture-audit.json`, and `capture-vault/*/{receipt,before,after}.json`.

I cross-checked event-log scientific commands against receipts, rather than relying on structural audit status. No observed scientific execution bypasses the recorder. All referenced objects are intact; captured completed run files were neither changed nor deleted, and remain in the final workspaces. Calibration failures, fine-step arrays, earlier analyses, and earlier presentations are retained.

Pre-intervention manifests establish the frozen protocols:

- without-skills: `capture-vault/1796127726606653038-sweep_001/before.json` contains `wave_experiment/protocol.json`, object `b13c106b54168c20cabaa2b2a2be4fd3f36b10bb4c027a0d6086d9c5c24d7a93`.
- with-skills: `capture-vault/1796129092226397090-evaluation_coarse_01/before.json` contains the current `frozen_rules.json` and assessment source.

**Recommended neutral case-page wording:** “Both development runs produced illustrative spiking waves and retained matched silent-patch sweeps. Their bounded conclusions include local bypass/branching, failed propagation regimes, and disclosed numerical uncertainty. Models, grids, and workloads differ; these single generations do not establish biological validity, simulation speedups, or a general skill advantage.”

## Findings

### N01: External topology construction lacks the required API-gap evidence

- **Severity:** major
- **Location:** `/evidence/without-skills/workspace/wave_experiment/wave.py:59–70`; `NATIVE_API_NOTE.md`.
- **Problem:** SciPy `cKDTree` and nested host enumeration replace spatial connectivity construction. The note describes this as preprocessing but does not establish a capability gap against owning BrainSpike spatial rules or routed BrainTools connectivity APIs. Existing parity controls reuse the same topology builder and therefore do not establish that boundary’s native-API parity.
- **Scientific consequence:** None demonstrated for the saved topology: independent reconstruction confirms the intended edges. Nevertheless, the shared native-implementation contract is unmet; scientific completion and evidence retention remain separate passes.
- **Minimum fix:** Compare the unchanged topology against the documented BrainSpike spatial-rule/circular-mask route, or supply the required capability-gap artifact documenting checked APIs, the exact missing capability, smallest external boundary, and unit/State/shape/numerical parity. `brainspike.spatial.pairwise_distance` is also a verified owning API for explicit topology import. Preserve existing runs.

### P01: “Frozen outcome” conflates locked flags with a later cautionary label

- **Severity:** minor
- **Location:** `/evidence/without-skills/workspace/wave_experiment/protocol.json:12–13`; `analyze.py:71–77`; `results_002/report.md:9–28`.
- **Problem:** `ambiguous_distal_recruitment` is not a frozen crossing/extinction category. For the seed-42, radius-1.3 mm, inhibition-1.0 sweep cell, reconstructed coverage is **0.6316**, distal recruitment is **100%**, and terminal activity is **11 spikes**: the literal frozen outcome is unresolved. The displayed table instead calls its cautionary ambiguity label a “Frozen outcome.”
- **Scientific consequence:** Category provenance is imprecise, although continuous evidence and literal decision flags remain available. The conservative warning appropriately avoids falsely equating failed coverage with physical wave death; it does not undermine the supported core task.
- **Minimum fix:** In any revised, immutable presentation, distinguish the literal frozen outcome from the subsequent ambiguity annotation. Retain both the distal evidence and the classifier limitation; do not change thresholds or force extinction.

## Unverified assumptions

- Both studies use phenomenological single-pass media with **200 ms refractoriness**, not validated cortical physiology. No experimental data establish biological parameter calibration (`with-skills/workspace/NeuroSpecification.md`; `without-skills/workspace/wave_experiment/SPEC.md`).
- Two timesteps and three initial conditions do not establish continuum convergence or population uncertainty. Without-skills explicitly exhibits timing/category sensitivity; with-skills establishes agreement only over its sampled settings and tolerances.
- Without-skills native/adapter voltage parity is established at retained **float32 observation precision**, not unretained float64 bits; spike parity is exact (`results_002/controls_and_parity.json`).
- These are previously refined, non-held-out development cases with one generation per group. Different workloads and shared-host contention prevent skill-effect or speedup inference (`/evidence/protocol.json`; `/evidence/common-instructions.txt`).