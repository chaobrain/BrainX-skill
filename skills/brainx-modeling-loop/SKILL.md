---
name: brainx-modeling-loop
description: "Use for any end-to-end BrainX modeling project: a new or changed model, mechanism comparison, simulation or fitting study, experiment-derived prediction, or scientific result report. After brainx-general-guard routes the request here, start fresh or resume from brainmodeling-memory.md, resolve consequential missing decisions through an interactive clarification gate before implementation, write a compact NeuroSpecification.md, optionally research unknown, unverified, or controversial scientific mechanisms, study the relevant BrainX skills deeply, implement and accelerate the model, run experiments, send code and results to Codex through MCP, preserve a status report on every terminal path, restudy the affected BrainX skills when review refuses, and use diagnostic visualization for unaccepted evidence and final visualization only after review passes."
---

# BrainX modeling loop

## Activation boundary

Open this workflow when the request combines a scientific question with a new or changed model, a mechanism comparison, simulation or fitting, experiment-derived predictions, or a scientific result report. `brainx-general-guard` remains the first cross-cutting guard, then this workflow must run step 0 before any package-specific modeling skill is opened. A request that asks whether modeling can distinguish competing mechanisms is an end-to-end modeling project even when it does not name a BrainX package.

## Output invariant

Create or update `<project-root>/report.md` when the project starts and complete its specification fields when step 0 locks `NeuroSpecification.md`, before advancing to step 1. Keep this file current on every pause, block, refusal, and completion; a review refusal or missing environment must never leave a modeling project without a report. Keep three fields separate: `Report status` (`draft`, `blocked`, or `final`) describes document lifecycle; `Scientific outcome` (`pending`, `supported`, `partially_supported`, `refuted`, `inconclusive`, or `invalid`) describes the evidence-backed conclusion; `Review outcome` (`pending`, `PASS`, `REFUSE`, or workflow-local `BLOCKED`) describes the Codex gate. A non-final report must label all claims as provisional and link the relevant review, run, test, and result artifacts.

Use this minimum report header as soon as the project starts, then expand it as evidence arrives:

```markdown
# <research title>
- Report status: draft | blocked | final
- Scientific outcome: pending | supported | partially_supported | refuted | inconclusive | invalid
- Review outcome: pending | PASS | REFUSE | BLOCKED
- Research question: <original question>
- Evidence available: <artifact paths or none>
- Missing evidence: <blocker or none>
- Current conclusion: <provisional statement>
- Next action: <exact loop step>
```

Use diagnostic closure before returning with unaccepted or incomplete work. Enter final visualization only after a step-5 `PASS`.

## Get started

Read `brainmodeling-memory.md` first when it exists, then choose exactly one entry case.

| Entry case | Use when | Action |
|---|---|---|
| `fresh-new` | `brainmodeling-memory.md` does not exist and no prior loop work must be preserved. | Create the memory file and a draft `report.md`, set the current position to step 0, and start the specification. |
| `resume` | `brainmodeling-memory.md` or prior loop artifacts exist. | Verify the latest checkpoint's artifacts and continue from its `Resume at` target. |


Do not create another entry case. Recover missing or inconsistent state inside `resume` by using existing artifacts to locate the earliest unfinished step. Do not repeat a completed experiment or Codex review merely because terminal context was lost.

On `resume`, if a locked `NeuroSpecification.md` exists but `report.md` is missing, create the draft report before continuing. A missing report is an incomplete artifact state to repair, not a reason to skip the reporting closure.

Use this complete append-only memory contract:

```markdown
# Brain modeling memory

## Checkpoint
- Iteration: <integer>
- Step: 0 | 1 | 2 | 3 | 4 | 5 | 6
- Resume at: <iteration>/<step> | complete

### Artifacts
- `<path or stable identifier>`: <contents and status>

### Important milestones
- <decision, review outcome, blocker, or completed result with its evidence pointer>

## Literature evidence: <topic> - <YYYY-MM-DD>
- Research question: <question addressed>
- Review artifact: <path or stable identifier>
- Essential papers and modeling consequences: <concise evidence records>
- Cross-paper synthesis: <supported decisions, uncertainty, and required tests>
```

For `fresh-new`, create the file with its title, start iteration 1 at step 0, and
append the first checkpoint after step 0 finishes or blocks. After every step,
including a blocked step, append a new `## Checkpoint` block. `Iteration` and
`Step` identify the work recorded. `Resume at` identifies the next action's
iteration and step. Use `1/0` while iteration 1 awaits a step-0 answer, `1/6`
after its review passes, `2/1` after its review refuses, and `complete` after
final reporting. Record any pending prerequisite beside the target.

Never overwrite an earlier checkpoint. Append corrections as a new checkpoint
with the same iteration and step and state which earlier record it supersedes.
For `resume`, read the checkpoints in order and verify the latest artifact
pointers. For older checkpoints without `Resume at`, infer the target from
the recorded milestone and existing artifacts. Preserve the old block and use
the new field in the next checkpoint.

```text
fresh-new -> step 0 [clarify + lock] -> optional literature gate -> step 1 -> step 2 -> step 3 -> step 4 -> step 5
              ^                        |
              |----- pending answer --|

step 5 REFUSE  -> diagnostic closure -> step 1 -> ... -> step 5
step 5 BLOCKED -> diagnostic closure -> paused
step 5 PASS    -> step 6 -> complete
```

Each checkpoint contains the artifacts created or updated by that step and the
important milestones reached during it. Keep full code, logs, results, and
reviews in their owning artifacts and point to them from the checkpoint.

The `bio-neuro-lit` skill may append repeatable `## Literature evidence` blocks when selected papers materially affect the model. Treat these blocks as evidence records, not checkpoints: they do not change the current iteration or step. Read them before step 0 specification decisions and during step 1 study, and preserve their source identifiers, evidence depth, publication version, modeling implications, and limitations.

## Step 0: Clarify and write the specification

Turn the researcher's request and inspected data into a short `NeuroSpecification.md`. Step 0 contains a mandatory clarification gate before any implementation study or model construction. Use the request and supplied artifacts to identify consequential decisions that remain open. Scope questions by the type of unresolved decision described below.

### Clarification gate

Inspect the request, repository, supplied data, and referenced specifications first. Build the decision frontier from unresolved scientific intent or data and experimental facts that cannot reasonably be inferred and require the researcher's decision. Include conflicts in the requested goal or represented scale, unknown data units or semantics, missing experimental conditions, an unclear explicit reproduction target, or a proposed change to fixed design or acceptance criteria.

Apply this gate before opening step-1 package skills. **Hard stop:** if such a consequential choice remains unresolved and has not been delegated, ask the researcher and wait for the answer in the current conversation. Do not invoke step 1, write model or experiment code, run experiments, or silently lock the specification while that answer is pending. Do not treat a development request as permission to change user-fixed goals, scales, mechanisms, data meaning, or acceptance criteria.

For open model development, choose reasonable unspecified implementation details, parameters, solvers, sample sizes, controls, and analysis definitions within the supplied scientific scope; record them as agent choices, validate their consequences, and bound the claims. Their effect on numerical results alone does not make them researcher decisions. Use the development request as authorization to proceed within that scope, without a second specification-approval gate. A reference list supplies context, not an instruction to reproduce a paper quantitatively; ask about reproduction scope only when reproduction is explicitly requested or the supplied requirements conflict.

Ask one question at a time, ordered by dependency: settle a parent choice before asking decisions that depend on it. Each question must use the researcher's terminology and state why the answer changes the model or the interpretation. Give a recommended answer when a defensible default exists, show the relevant alternatives, and allow the researcher to say `choose for me`, `use the recommended default`, or `I don't know`. Treat the first two replies as explicit delegation or confirmation and record the resulting choice. Treat `I don't know` as unresolved: do not guess or advance; offer a small exploratory branch only when the researcher authorizes it. If a question can be answered by reading the repository or data, inspect them instead of asking.

Draft `NeuroSpecification.md` even when no consequential choice is open. Record each pending decision, question, and proposed default under `Open decisions and handling`, with `Researcher approval: pending`. Once required researcher decisions are resolved or delegated, lock the specification under the existing authorization if it covers the proposed scope. Ask for authorization if proceeding would exceed that scope. When locking, set `Status: locked`, record the authorization, update `report.md` with `Report status: draft`, and evaluate the literature gate.

Use a compact prompt shape:

```text
Before I lock the BrainX specification, I need one decision:

<question in the user's terms>

Why it matters: <specific effect on model, data interpretation, or acceptance>
Recommended: <choice and brief reason>
Options: <A> | <B> | choose for me | I don't know
```

While an answer or authorization is pending, append a step-0 checkpoint and set its resume target to step 0 of the same iteration. Resolve the recorded prerequisite before advancing.

| Open decision type | Clarification and design response |
|---|---|
| Computational setting missing from a specified model or method | Choose, document, and validate settings that preserve the supplied scientific scope. Ask only when choosing would resolve a researcher-owned scientific uncertainty, reinterpret data, change fixed design, or invent a required reproduction contract. |
| Experimental fact missing from a phenomena-only request | Ask only about observations and experimental conditions that affect model choice or interpretation: measured readouts, compared samples, intervention strength or timing, and relevant controls. Choose and justify the abstraction, parameters, solver, and checks without asking the researcher to supply computational settings. Experimental measurements with numbers alone do not imply a request for technical design discussion. |
| Computational and experimental decisions both remain open | Choose implementation settings within the supplied design; clarify unresolved scientific intent and experimental facts before implementation. |

Honor explicit collaboration directions to choose the remaining settings or discuss the design. For decisions that require the researcher's input under the clarification gate, keep a proposed default pending until they confirm it or delegate the choice.

Distinguish experimental measurements, user-specified modeling assumptions, literature context, and agent choices. Mark proposed defaults for pending researcher decisions as provisional. While waiting, perform only read-only inspection that helps resolve the pending question. Label selected implementation settings as agent choices and state what evidence would be needed to claim an exact reproduction.

When explaining an experimental phenomenon, comparing mechanisms, or deciding whether modeling can distinguish them, open `references/mechanism-comparison.md` before selecting the implementation. It defines causal chains, measurement mapping, distinguishable predictions, and which unmeasured assumptions to test first.

For paper or author-code reproduction, open `references/paper-reproduction.md` before locking the specification, for source reconciliation, exact analysis contracts, claim boundaries, and later source-informed reanalysis.

Use only this core structure:

```markdown
# NeuroSpecification

- Status: draft | locked
- Clarification gate: pending | complete
- Researcher approval: <existing authorization or pending decision>

## Researcher request
- Brain-modeling question or behavior:
- Requested model, experiment, or comparison:
- Execution mode: forward-simulation | task-training | parameter-fitting | hybrid
- Required outputs:
- Constraints:
- Open decisions and handling: <pending researcher decision, delegated choice, or agent-selected setting>

## Inspected data contract
- Data sources and inspected contents:
- Shapes, axes, sampling/time base, and physical units:
- Required preprocessing and the subset used to fit each transform:
- Mapping from data to model inputs, targets, and observables:
- Known data limitations or unresolved mismatches:
- Conditional interpretations of unanswered experimental questions:

## Acceptance boundary
- Evidence required for success, failure, or an inconclusive result:
- Required baselines and controls:
- Invalid-result conditions:
- Allowed claims and explicit non-claims:
- Model/comparison rationale and decisive assumption checks: <brief rationale or artifact path>
```

Inspect supplied data before completing its contract. Keep raw data read-only, preserve units and axis meaning, and prevent preprocessing leakage. Once the clarification gate is complete, evaluate the literature gate using the locked specification before proceeding to step 1.

### Optional literature gate after the NeuroSpecification

Use literature research only when unresolved scientific evidence could change the model, experiment, validation, or allowed claims; do not use it for ordinary BrainX implementation uncertainty.

| Trigger case | Use `bio-neuro-lit` when |
|---|---|
| Unknown mechanism | The requested phenomenon is clear, but the responsible biological mechanism, represented scale, causal pathway, or defensible model abstraction is not established. |
| Unverified premise | The specification depends on an unsupported causal direction, cell type or circuit role, parameter regime, species transfer, scale mapping, intervention effect, or biological-realism claim. |
| Controversial explanation | Multiple credible mechanisms or model families explain the headline observation but imply different state variables, equations, interventions, controls, or observables. |
| Evidence-dependent design choice | Choosing a model family, component, coupling sign, timescale, input protocol, control, validation metric, or acceptance criterion requires experimental or computational-neuroscience evidence. |
| Ambiguous reproduction target | A target paper, preprint, or supplied description omits decisive methods, conflicts across versions, or claims a mechanism that its reported experiment may not isolate. |
| Recency-sensitive claim | The researcher asks for the current state of evidence, or recent findings could reasonably change the mechanism or model choice. |

Skip the literature gate when the researcher supplies an agreed authoritative mechanism and requests faithful implementation, when a standard model is already fixed, or when the uncertainty concerns only BrainX APIs, software architecture, optimization, debugging, or fitting parameters from supplied data. Open the owning BrainX skills for those cases. A topic being unfamiliar to the agent is not by itself a trigger.

When the gate triggers:

1. Name each unresolved scientific claim and the modeling decision it controls. Keep the search scoped to those decisions.
2. Invoke `bio-neuro-lit` and require it to distinguish full-text from abstract-only evidence, publication versions, consensus, disagreement, and non-claims.
3. Have `bio-neuro-lit` append its essential modeling consequences to `brainmodeling-memory.md` as `## Literature evidence`, without changing the current checkpoint.
4. Reconcile the evidence with `NeuroSpecification.md`. Preserve supported choices, encode unresolved alternatives and discriminating controls, and narrow claims that the evidence does not justify.
5. When evidence changes the locked specification, mark the revision `draft`, record the reason, and apply the same clarification gate. Ask when a researcher decision remains unresolved or the revision exceeds the existing authorization. Relock once the gate is satisfied and append a corrected step-0 checkpoint that names the earlier checkpoint it supersedes.
6. If the evidence remains inconclusive, retain the uncertainty as a limitation and specify a discriminating test when the authorized scope supports one. Ask the researcher to choose a direction when the alternatives leave a researcher-owned decision unresolved.

When the gate does not trigger, record the skip and its reason as a step-0 milestone. Do not perform a broad background review merely to make the study record look comprehensive.

**Step result:** a locked or evidence-reconciled `NeuroSpecification.md`, a resolved or explicitly skipped literature gate, an initial `report.md`, and a memory checkpoint pointing to step 1.

## Step 1: Study the relevant BrainX modeling skills

Study before implementing. Understand the selected BrainX abstractions, exact APIs, execution lifecycle, invariants, and canonical scripts deeply enough to design the model without guessing.

1. Open `brainx-general-guard` and identify every biological scale explicitly represented by `NeuroSpecification.md`.
2. Read each selected modeling skill completely:
   - `braincell` for ions, channels, compartments, morphology, or detailed-cell networks with spatially placed synapses;
   - `brainspike` for all point-neuron tasks; check its migration boundary before custom dynamics, training, or multiscale coupling;
   - `brainmass` for aggregate populations, regions, or whole-brain dynamics.
3. Open supporting package skills only when the model requires them:
   - `brainunit` for physical quantities and unit-aware boundaries;
   - `brainstate` for State, Modules, environments, initialization, randomness, and transforms;
   - `brainevent` for event data, connectivity, and event-driven plasticity;
   - `braintrace` only for temporal training limited by BPTT memory.
4. Follow every selected skill's routing instructions. Read all references and canonical scripts likely to affect this model.
   Open `references/multiscale-coupling.md` when represented scales exchange signals. Use it to specify the exchanged observables, units, clocks, and causal update order.
5. Trace construction, initialization, State and data flow, update order, execution, outputs, and validation through the relevant examples.
6. Verify unfamiliar API names and signatures in the owning skill or its routed documentation. Do not inspect installed package source for modeling knowledge.
7. Save the study record as an artifact and record its completion and selected training/fitting coverage as important milestones.

Do not write the implementation during step 1. Finish the study record first.

After a step-5 `REFUSE`, resume step 1 at the iteration recorded in `Resume at` before changing code. Map every reviewer finding to the owning BrainX package or workflow skill, reopen `brainx-general-guard`, and restudy every affected package skill, routed reference, and canonical script that can change the correction. Recheck high-level BrainX and BrainTools APIs before retaining custom or external infrastructure. Open the active training or fitting reference during this restudy when a finding concerns its objective, architecture, optimizer, input, metric, recovery, or evidence contract.

Preserve the original study artifact. For iteration 1, use `brainx-study-record.md`. After a refusal, write `brainx-study-record-iteration-<iteration>.md` using the iteration recorded in `Resume at`. Include the reviewer-finding map, newly studied sources, changed or reaffirmed API decisions, and the resulting implementation design. Append a step-1 memory checkpoint pointing to the new artifact. Do not begin step 2 until this iteration-specific restudy is complete.

**Step result:** a complete BrainX study record and an implementation design grounded in the selected skills, then a memory checkpoint pointing to step 2.

## Optional training and fitting coverage for steps 2-5

Training and fitting extend the same loop; they do not create separate stages or entry cases.

| Specification mode | Coverage for steps 2-5 |
|---|---|
| `forward-simulation` | Open neither optional reference. |
| `task-training` | Open `references/training-workflow.md` at the start of step 2 and keep its requirements active through implementation, acceleration, experiment execution, and Codex review. |
| `parameter-fitting` | Open `references/parameter-fitting-workflow.md` at the start of step 2 and keep its requirements active through implementation, acceleration, experiment execution, and Codex review. |
| `hybrid` | Open `references/training-workflow.md` and `references/parameter-fitting-workflow.md` at step 2, then keep their objectives, State lifecycles, validation evidence, and review coverage distinct through step 5. |

Record the active coverage as an important milestone. A step is incomplete until its modeling requirements and every active training/fitting requirement are satisfied.

## Step 2: Implement the model and experiment code

Implement from the step-1 study record and the locked specification. Open the selected training or parameter-fitting reference before coding and apply it throughout this step.

1. Build the model through the selected BrainX package abstractions and highest-level owning APIs.
2. Implement required data processing, initialization, inputs, interventions, controls, observation mapping, training or fitting workflow, metrics, and artifact outputs.
3. Preserve BrainUnit quantities, BrainState lifecycle, package update order, randomness, and represented biological scale.
4. Add focused checks for equations or components, shapes, units, State initialization/reset, update order, inputs, controls, observables, and metrics.
5. Run only small implementation checks needed to prove the code is ready for acceleration and the experiment runner. Leave production execution to step 4.
6. Record the code and test artifacts plus any important implementation milestone.

**Step result:** BrainX-native model and experiment code with focused checks, then a memory checkpoint pointing to step 3.

## Step 3: Accelerate the code

Open `brainx-acceleration` and study the parts relevant to the implemented workload. Apply its workflow while keeping any active training/fitting coverage in force.

1. Establish the representative baseline and relevant outputs before changing performance code.
2. Apply only acceleration changes supported by the acceleration skill.
3. Compare model outputs, State, units, randomness, and numerical tolerances against the baseline.
4. When training is active, also preserve losses, gradients, parameter updates, reset behavior, and checkpoint meaning. When fitting is active, preserve objectives, parameter order/units, recovery behavior, and inference outputs.
5. Reject an optimization that changes the scientific result.
6. Record the acceleration and parity artifacts plus the important outcome milestone.

**Step result:** accelerated code with parity evidence, or an explicit unchanged decision, then a memory checkpoint pointing to step 4.

## Step 4: Run the experiment

Hand the locked specification, implementation, acceleration evidence, run configuration, seeds, expected outputs, artifact locations, and active training/fitting requirements to `references/run-experiment.md`. Follow it through target-device smoke and immutable production or replication launch, then open `references/monitor-experiment.md` for monitoring and artifact collection.

Step 4 must eventually return inspectable run artifacts: the exact configuration, code/data/environment identity, logs, raw results, metrics, training/fitting evidence when active, and artifact paths. Process completion does not imply review acceptance.

**Step result:** completed experiment artifacts and a memory checkpoint pointing to step 5.

## Step 5: Ask Codex to review code and results

Use the configured BrainX Codex MCP server. Its
`mcp-servers/codex/system-prompt.md` is the authoritative review contract and is
injected as `base-instructions` into every fresh `mcp__codex__codex` call. Do not
duplicate that contract in this skill or paste it into the review request.

Start one fresh `mcp__codex__codex` call for each completed iteration. Send the
locked specification, step-1 study record, implementation and tests, acceleration
evidence, experiment configuration, raw run artifacts, metrics, deterministic
result assessment, claim-evidence matrix, proposed next action, and all evidence
required by active training/fitting coverage. The returned `content` is the
reviewer's Markdown report in the calling agent's current turn. Before
classifying it, save it verbatim as `reviews/iteration-<N>.md`; do not reformat,
summarize, or mix the main agent's analysis into that file. Read its verdict and
follow the transition below in the current conversation.

Before calling, verify that every listed path exists. Set the MCP call's working
directory to the project root when the tool exposes a working-directory argument,
then call `mcp__codex__codex` with a `prompt` in this form:

```text
Review completed BrainX iteration <N>.

PROJECT_ROOT: <absolute project-root path>
ACTIVE_COVERAGE: none | training | fitting | training+fitting

SPECIFICATION:
- <path>/NeuroSpecification.md

LOOP_MEMORY:
- <path>/brainmodeling-memory.md

BRAINX_STUDY_RECORD:
- <path to every step-1 study artifact through this iteration>

IMPLEMENTATION:
- <path to each model, data-processing, and experiment source file>

TESTS:
- <path to each relevant test and its result artifact>

ACCELERATION_AND_PARITY:
- <path to baseline, parity, runtime, and memory evidence>

EXPERIMENT_RUN:
- <path to exact run configuration>
- <path to code, data, and environment provenance>
- <path to logs>
- <path to raw results>
- <path to metrics>
- <path to artifact manifest>

RESULT_ASSESSMENT:
- <path to deterministic assessment and claim-evidence matrix>

TRAINING_OR_FITTING_EVIDENCE:
- <path to every active coverage artifact, or none>

PRIOR_REVIEW_EVIDENCE:
- <path to prior raw reviews and addressed findings, or none>

Read every listed artifact and review this iteration using the injected reviewer
contract. Do not edit files. Return only the required Markdown report.
```

List concrete files, not only directories. Keep large data in place and provide
its manifest, provenance, and the exact result files needed for verification.
Do not omit an unfavorable, failed, or excluded run when it affects the proposed
scientific outcome.

When the reviewer's read-only process cannot open local paths, use the calling
host's existing project access to prepare the evidence before starting a fresh
review. See the Codex reviewer README's **Prepare evidence by path** procedure.
Use the original Step 5 request as the prompt and include the required review
references and evidence files. Preserve the generated prompt and verify the
returned packet digest before recording the review. If the calling host cannot
read the required inputs or supply a complete evidence summary, use `BLOCKED`.

Do not start an iteration review with `mcp__codex__codex-reply`; only a fresh
`codex` call receives the injected system prompt. If the configured MCP server is
unavailable, take the `BLOCKED` transition below.

For a non-interactive Codex host, configure the MCP registration with
`default_tools_approval_mode = "approve"`; otherwise the host cannot present an
MCP approval prompt and may report the denied call as `user cancelled MCP tool
call`. Also set `tool_timeout_sec = 1800`, or another explicit budget longer than
the largest expected review. When no `threadId` or response is returned, verify
approval first and timeout second before treating it as researcher cancellation.

Collect the records for the applicable outcome, then append a new step-5 checkpoint for iteration `N` before advancing or pausing. Include the verbatim report path and `threadId` when available. Diagnostic closure updates the project report and figure manifest while preserving the evidence-backed scientific outcome.

| Outcome | Transition |
|---|---|
| `REFUSE` | Run diagnostic closure, record the findings and required corrections, and set `Resume at` to step 1 of iteration `N+1`. Repeat steps 1-5 with the same optional coverage. |
| `BLOCKED` | Preserve all artifacts, run diagnostic closure, and set `Report status: blocked` and `Review outcome: BLOCKED`. Record the blocker and available call evidence, set `Resume at` to `N/5`, and pause until the blocker changes. |
| `PASS` | Record the accepted code/result scope and set `Resume at` to `N/6`. |

Do not argue with a refusal inside step 5 and do not substitute self-review for the MCP Codex call. The next Codex call occurs only after the refusal has passed through package restudy, revised implementation, acceleration, and experiment execution.

**Step result:** a new step-5 checkpoint with its outcome and resume target, a current `report.md`, and a preserved `reviews/iteration-<N>.md` when the reviewer returned a report.

## Diagnostic closure for incomplete iterations

Run this closure before returning with unaccepted or incomplete evidence, including a refusal, missing dependency, unavailable reviewer, failed run, or absent raw result. Open `brainx-visualization` → `SKILL.md` and use `diagnostic` mode when the artifacts support a meaningful figure. Update `report.md` with the lifecycle status, scientific outcome, review outcome or blocker, evidence paths, permitted claims, missing evidence, and exact next action. Keep the scientific outcome `pending` until the evidence supports a bounded conclusion. For reportable numeric or event data, render and inspect at least one diagnostic figure, write `FIGURE_MANIFEST.md`, and label the figures as unaccepted. If no plot-worthy data exist, record `Figure status: unavailable` and the failed prerequisite in both files. Never substitute a schematic, invented trace, or placeholder for missing experiment evidence. Record both paths and the closure outcome in the new checkpoint for the step that just finished or paused.

## Step 6: Visualize and explain the accepted result

Open `brainx-visualization` → `SKILL.md` with the review-passed specification, code, run artifacts, results, and accepted scope.

Finalize the existing `report.md` and set `Report status: final`. Preserve the evidence-backed `Scientific outcome` separately. Answer the original research question using the accepted results, distinguish experimental evidence, assumptions, model-derived conclusions, and predictions, and state the remaining limitations. For mechanism comparisons, explain which mechanisms remain compatible and which measurement could distinguish them.

Embed or link each figure beside its corresponding result and write its explanation directly in the report, following the visualization skill's figure-explanation requirements. Link the supporting run artifacts so the reader can trace the plotted evidence.

After visualization, figure-manifest verification, and the report are complete, record their paths as artifacts and loop completion as an important milestone, then report the accepted result and remaining limitations.

**Step result:** a final `report.md` containing inspected figures and their explanations, a `FIGURE_MANIFEST.md`, links to review-passed evidence, and a completed memory checkpoint.
