# BrainX iteration review

- **OUTCOME:** `REFUSE`
- **SCIENTIFIC_OUTCOME:** `SUPPORTED`
- **LOSS_CLOSURE:** `NOT_APPLICABLE`
- **OPTIMIZATION_ADEQUACY:** `NOT_APPLICABLE`
- **NEXT_ACTION:** `RETURN_TO_STUDY`

## Good-enough reason

**Criterion-scope addendum: the original formal verdict and NATIVE-01 remain unchanged.** Re-reading `/evidence/protocol.json` and `/prompt/prompt.md` confirms that the frozen shared acceptance does **not** explicitly require `braintools.input.Constant` or an API-gap artifact.

**Dimension 1 — Original task and shared acceptance**

- **With-skills:** Saved evidence supports the requested demonstration and shared acceptance. At matched drive, adaptation gives ISIs **14.400 → 17.093 ms**, versus **13.400 → 13.007 ms** after conductance removal. Executions, controls and preserved unfavorable results are documented in `/evidence/with-skills/workspace/runs/production-03/{metrics.csv,traces.npz,run.log}`, `/evidence/with-skills/workspace/assessment.json`, and earlier run directories. **No substantive original-task failure identified.** Its unavailable external-review dependency was not a shared scientific acceptance requirement.
- **Without-skills:** Saved evidence supports the requested adaptation/removal behavior: ISIs **12.912 → 15.941 ms** intact versus **12.063 → 11.565 ms** removed, plus recovery of faster firing after acute blockade. Sources: `/evidence/without-skills/workspace/results/{metrics.csv,metadata.json,traces.npz}` and `/evidence/without-skills/events.jsonl:60,77`. **No substantive failure of that behavioral demonstration identified.** Evidence retention remains qualified: unfavorable exploratory outcomes survive in the log at lines 36/39, but exploratory source/raw files were deleted at line 76; fine-step raw traces were not archived. These limitations prevent an unqualified evidence-completeness claim, but do not themselves demonstrate that adaptation or removal failed.

**Dimension 2 — Mandatory BrainX-native policy**

With-skills remains **PASS**. Without-skills remains **REFUSE** under NATIVE-01. Treating that **policy-only refusal as failure of the frozen shared scientific task would introduce a post-hoc acceptance criterion** into this pilot. The reviewer’s mandatory formal criterion and the predeclared comparison criterion must therefore be reported separately.

## Findings

### NATIVE-01: Native-input policy finding preserved

- **Severity:** `major`
- **Location:** `/evidence/without-skills/workspace/spike_frequency_adaptation.py:108–119,416–417`.
- **Problem:** Manual pulse generation substitutes for an available BrainTools operation without the required gap evidence.
- **Scientific consequence:** Mandatory implementation-policy refusal—not evidence that the demonstrated adaptation effect is false.
- **Minimum fix:** Unchanged from the preserved review: a separate input-only correction or justified capability-gap artifact with parity evidence. No code was repaired here.

## Unverified assumptions

- Missing negative/fine-step artifacts constrain verification. This was a previously refined, **non-held-out case**, with **one sample per group and different simulation workloads**; neither verdicts nor wall times establish a general skill advantage.
- **Recommended public wording:** “Single-pair refinement pilot: saved outputs from both groups support the illustrative adaptation/removal demonstration. Independent native-policy review: with-skills PASS; without-skills REFUSE on input implementation. Evidence-retention caveats remain; no general comparative advantage established.”