# BrainX Skill Workspace Implementation Plan

### Why BrainX skill?

BrainX is an differentiable, extensible, high performance and JAX-integrated infrastructure for brain simulation, and is designed around the practical workflow of modern computational neuroscience researchers. at the same time, the researchers are the target users of BrainX.

With the rise of AI coding agents such as Codex and Claude in 2026, agents are becoming increasingly embedded in researchers’ daily programming workflows. Researchers now expect an agent to use appropriate APIs, construct experiments, debug simulations, optimise performance, and modify code without changing its scientific meaning.

Generic coding agents, however, do not automatically understand the BrainX API cleanly, so it sometimes might produce messy, low performance code, then the user of brainX can't utilize the power of coding agent and BrainX at the same time easily.

### Mission
The skill is filling the gap: letting the codex understand the BrainX system, so that BrainX user utilize both powerful tools without effort or prior expertise.

The design of BrainX skill, mirror the guideline of Anthropic and other scientific computing package skills(e.g Nvidia scikit), follows the pattern of progressive disclosure: compact core skill defines the core concepts and standard workflows, while package-specific, variations of APIs, libraries knowledge lives in separate Markdown references.

This ensures two advantage: first, it avoids the agent from opening useless context, allowing the codex to perserve the original reasoning and generalized ability while integrating with BrainX. Second, extensibility, just like BrainX ecosystem itself, that future APIs built on the current core can be added directly as new Markdown files without rewriting the whole skill.



Use skill-root-relative paths inside published Markdown. For a cross-skill route, name the installed skill and then the path inside its root, such as `brainstate` → `references/simulation-environment.md`. Keep checkout paths in authoring documentation.

## 1. Primary Skill List

```text
skills/
├── brainx-modeling-loop/
├── brainx-research/
├── brainx-goto/
├── brainx-evaluate/
├── brainx-review/
├── brainx-general-guard/
├── bio-neuro-lit/
├── package-skills/
│   ├── brainunit/
│   ├── brainstate/
│   ├── braincell/
│   ├── brainevent/
│   ├── brainmass/
│   ├── brainspike/
│   └── braintrace/
├── brainx-acceleration/
├── brainx-visualization/
└── brainx-install/
```


## 2. Skill Layer Design

### File-first research

Use `brainx-research` to freeze and query the protocol and specific evidence records, `brainx-evaluate` for method-specific numerical checks, and `brainx-review` to prepare frozen review materials. The local CPU decay demonstration joins these records independently of Studio. The existing modeling workflow remains available while the replacement and its evidence paths are validated.

The Coordinator uses [GoTo](skills/brainx-goto/SKILL.md) to select bounded work using those existing methods and scientific algorithms. Record actual follow-up against the original choice, expected evidence, and frozen research references.

The migration baseline is `702d150ba570dd5220bd6b687ccb6e1f70b73574`. Use the [joint specification](contracts/research-v1/common.md) for the replacement and the [CPU fixture](skills/brainx-research/references/local-decay.md) to check the first executable path.

### Native role definitions

The `agents/` sources define Coordinator, five scientific specialists, and Reviewer. Use `brainx roles export codex` or `brainx roles export claude` to produce a JSON mapping from filenames to native configuration text. The local checkout uses `node installation/bin/brainx.js roles export <codex|claude>`.

Run `brainx roles install <codex|claude>` from the project root to place the definitions in the native agents directory. Use `brainx roles remove <codex|claude>` to remove receipt-owned files that still match the installed file identity and content. Existing project roles and local edits are preserved. The installer reports the files it preserves.

The eight existing responsibilities map to five specialists. Mechanism takes Mechanism and Scale, Modeling takes Dynamics and Connectivity, Simulation takes Simulation, Adaptation takes Adaptation, and Analysis takes Observation and Validation. Use Coordinator for the root instructions and use the applicable specialist through the provider's native tool. Independent review requires separate identity and isolation evidence under the frozen policy. [Codex role configuration](https://learn.chatgpt.com/docs/agent-configuration/subagents) · [Claude Code role configuration](https://code.claude.com/docs/en/sub-agents)

### Migration baseline

| Current path | Migration evidence to retain |
| --- | --- |
| `brainx-modeling-loop`, steps 0–1 | User scope, consequential clarifications, locked specification, optional literature gate, and the actual source pages consulted. Read existing `brainmodeling-memory.md` and `NeuroSpecification.md` when handling historical work. |
| Steps 2–4 | Runnable model, acceleration and scientific equivalence, exact configuration, data and environment, actual execution status, raw output, and logs. Reuse local BrainX APIs and domain scripts. |
| Steps 5–6 and resume | Frozen reviewed subject and findings, scoped repair and rerun, review outcomes and limits, plots and explanation, existing checkpoint/artifact relationships. Review independence needs evidence beyond the legacy Codex MCP thread. |
| `installation/lib/{installer,bundle,receipt,adapter-transaction}.js` and `adapters/` | Existing package name `brainx-skill`, `brainx` binary, manifest discovery, per-provider Skill roots and receipt-owned updates. Role configuration ownership and native discovery require direct provider tests before rollout. |
| `mcp-servers/codex/server.mjs` | Legacy reviewer uses Codex App Server for fresh and resumed review threads. Keep the legacy installation path until native replacement meets equivalent review and history requirements. |

### bio-neuro-lit

#### Purpose and boundary

- Boundary: literature discovery, selective reading, evidence comparison, and synthesis for biology, neuroscience, and computational neuroscience.
- Primary discovery: the existing Europe PMC MCP `search_articles` and `get_article` tools.
- Default reading: the existing Full-Text Resolver MCP `get_fulltext`, with `list_versions` when publication-version provenance affects interpretation.
- Optional recall expansion: the adapted Exa helper, limited to research-oriented searches and subordinate to structured Europe PMC metadata.
- Optional progressive reading: the adapted DeepXiv helper for known arXiv-compatible computational papers through `paper-brief`, `paper-head`, and `paper-section`.
- Exclude generic arXiv discovery, standalone OpenAlex search, Semantic Scholar, Gemini, Zotero, Obsidian, local-PDF libraries, and broad clinical retrieval that does not answer the user's question.

#### MCP deployment

- Use `npx brainx-skill mcp install` as the canonical one-command Codex setup.
- Install Europe PMC search as `europepmc`, the Full-Text Resolver as `fulltext_resolver`, and the BrainX reviewer as `codex`.
- Run the reviewer through Codex App Server stdio. Keep `codex` and `codex-reply` on the MCP side and verify fresh and resumed reviews with the real CLI against the loopback fixture.
- Keep managed runtimes and the ownership receipt under `~/.brainx/mcp`; preserve the reviewer server's relative bundle layout with its required `skills/` tree.
- Refuse to overwrite or remove user-owned MCP registrations. Keep installation idempotent and roll back registrations added during a failed run.
- Use `npx brainx-skill mcp remove` to remove only BrainX-owned registrations and runtime files.

#### Canonical workflow

1. Interpret the research question and generate a small set of biology/neuroscience-aware query variants.
2. Search Europe PMC, then use Exa only when recall expansion is useful and available.
3. Normalize candidates to title, authors, year, venue, abstract, DOI, PMID, PMCID, arXiv ID, source provenance, URL, and full-text status.
4. Deduplicate by PMCID, PMID, DOI, arXiv ID, then normalized title; prefer Europe PMC metadata on overlap.
5. Rank from titles, abstracts, and metadata, then deep-read only the papers that can materially affect the answer.
6. Use the Full-Text Resolver for normal biology and journal papers; use DeepXiv progressively for selected arXiv-compatible computational papers.
7. Extract question-relevant biological, experimental, and modeling evidence; mark abstract-only evidence and retrieved publication versions.
8. When an active `brainmodeling-memory.md` exists, append essential modeling-relevant article evidence without changing its checkpoint, iteration, or step.
9. Compare consensus, disagreement, methods, assumptions, limitations, and gaps, then answer the user's question without dumping search logs.

#### Progressive disclosure

Keep the source roles, canonical workflow, candidate contract, selection rules, evidence discipline, modeling-memory handoff, output structure, and costly failures in `skills/bio-neuro-lit/SKILL.md`. Keep exact Europe PMC and Full-Text Resolver schemas plus optional-helper commands in `skills/bio-neuro-lit/references/tool-contracts.md`. Route explicitly required original supplements missing from the reader to `references/required-supplements.md` for targeted official retrieval and provenance verification; this is not a local-PDF library workflow or replacement discovery engine. Keep reusable Exa and DeepXiv integrations in `skills/bio-neuro-lit/scripts/` and preserve their upstream MIT attribution in `skills/bio-neuro-lit/THIRD_PARTY_NOTICES.md`.

### brainx-modeling-loop

Use this workflow after `brainx-general-guard` for any end-to-end modeling project: a new or changed model, mechanism comparison, simulation or fitting study, experiment-derived prediction, or scientific result report. Its step-0 clarification gate runs before package-specific skills; the guard remains the first cross-cutting pass, while this workflow owns clarification, specification, literature gating, implementation order, review, and handoff.

#### Scientific design and researcher interaction

Run the mandatory step-0 gate after inspecting the request and supplied artifacts. Ask one dependent question at a time and wait for unresolved scientific intent or data and experimental facts that cannot reasonably be inferred and require the researcher's decision: conflicting goals or scales, unknown data units or semantics, missing experimental conditions, unclear explicitly requested reproduction, or changes to fixed design or acceptance criteria. Preserve the hard stop for those choices; keep the draft specification and step-0 checkpoint until resolved or delegated. Honor existing authorization and explicit delegation; `I don't know` leaves a researcher-owned choice unresolved.

For open model development, choose, document, and validate unspecified implementation details, parameters, solvers, sample sizes, controls, and analysis definitions within the supplied scientific scope. Record agent choices separately from user-fixed settings and experimental facts, freeze evaluation choices, and bound claims. Use the development request as authorization within that scope without a second specification approval. References alone do not require quantitative reproduction. Ask only when a choice changes the supplied scope or resolves a researcher-owned uncertainty; do not ask merely because numerical results depend on a parameter.

For mechanism comparisons, open `references/mechanism-comparison.md` during step 0 before choosing the implementation. Map causal explanations to distinguishing observations, preserve the required differences in the model, and check assumptions that could change the conclusion. Keep the detailed workflow in that reference.

#### Get started

Read `brainmodeling-memory.md` first and choose exactly one entry case:

| Entry case | Condition | Start position |
|---|---|---|
| `fresh-new` | No memory or prior loop work must be preserved | Step 0, with a draft `report.md` |
| `resume` | Memory or any prior loop artifact exists | Verified `Resume at` target |

Missing or inconsistent checkpoint data is recovered inside `resume`; it does not
create a third entry case. If a locked specification exists without `report.md`,
create the draft report before resuming the recorded step.

Keep the complete append-only memory contract in this `Get started` section:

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

Create only the title at `fresh-new`, then append one checkpoint after every
step, including a blocked step, beginning with iteration 1, step 0. Treat `Iteration` and `Step`
as the recorded work and `Resume at` as the next action. Never overwrite an
earlier checkpoint. Append corrections as a new checkpoint with the same
iteration and step and state which earlier record it supersedes. On `resume`,
verify the latest artifact pointers and follow the resume target. Infer the
target from milestones for older checkpoint blocks.

#### Fixed workflow

| Step | Action | Required result |
|---|---|---|
| 0 | Inspect the researcher request and data, resolve the mandatory clarification gate, lock the short `NeuroSpecification.md` under applicable authorization, then resolve or skip the optional literature gate | Locked `Researcher request`, `Inspected data contract`, and `Acceptance boundary`, reconciled with required literature evidence; initialize `report.md` as `draft`; a blocked gate remains at step 0 |
| Optional gate | Invoke `bio-neuro-lit` only when an unknown, unverified, controversial, ambiguous, or recency-sensitive scientific premise could change the model, experiment, validation, or claims | Essential evidence appended to memory; any specification revision passes the same clarification gate before relocking |
| 1 | Invoke `brainx-general-guard`, select the represented scales, and study the relevant modeling skills, references, APIs, and scripts. Use `references/multiscale-coupling.md` for exchange units, axes, clocks, and causal order when scales exchange signals. After refusal, map findings and restudy every affected route | Initial or iteration-specific BrainX study record and grounded implementation design |
| 2 | Implement the BrainX model, preprocessing, protocol, controls, metrics, tests, and active training/fitting coverage | BrainX-native model and experiment code |
| 3 | Open `brainx-acceleration`, improve the workload, and prove scientific parity | Accelerated code or an explicit unchanged decision |
| 4 | Open `references/run-experiment.md`, then `references/monitor-experiment.md` | Inspectable experiment artifacts |
| 5 | Start a fresh Codex MCP review and use its injected `mcp-servers/codex/system-prompt.md` contract | A new checkpoint with the outcome and resume target, plus any returned review output and `threadId` |
| 6 | Hand review-passed evidence to `brainx-visualization` and finalize the report | Final `report.md`, inspected figures, `FIGURE_MANIFEST.md`, and completed memory |

The optional literature gate follows the initial NeuroSpecification and remains inside step 0 rather than creating a new checkpoint number. Trigger it for unknown mechanisms, unsupported scientific premises, competing explanations, evidence-dependent design choices, ambiguous reproduction targets, or recency-sensitive claims. Skip it for fixed canonical mechanisms and uncertainty limited to BrainX APIs, implementation, optimization, debugging, or data-driven fitting.

After step 0 locks, every modeling project keeps a project-level `report.md`.
Keep its document lifecycle (`draft`, `blocked`, `final`), scientific outcome
(`pending`, `supported`, `partially_supported`, `refuted`, `inconclusive`,
`invalid`), and review outcome (`pending`, `PASS`, `REFUSE`, `BLOCKED`)
separate. Before a refused or blocked transition, run diagnostic closure: update
the report and, when numeric or event data exist, render a diagnostic figure and
`FIGURE_MANIFEST.md`; when no plot-worthy data exist, record the missing
prerequisite explicitly in both files. Mark diagnostic results provisional and
record their artifacts in the new
checkpoint for the finished or paused step. On `REFUSE`, step 5 records the
reviewed iteration and sets `Resume at` to step 1 of the next iteration.
`BLOCKED` keeps the resume target at the current iteration's step 5 and records
the blocker and available evidence. `PASS` sets the resume target to step 6,
which uses final figures linked to review-passed evidence.

#### Optional training and fitting coverage

Training and fitting are optional coverage additions across steps 2-5 and any
step-1 refusal restudy, not standalone stages:

| Specification mode | Coverage |
|---|---|
| `forward-simulation` | Open neither optional workflow. |
| `task-training` | Keep `references/training-workflow.md` active through implementation, acceleration, experiment execution, and Codex review. |
| `parameter-fitting` | Keep `references/parameter-fitting-workflow.md` active through implementation, acceleration, experiment execution, Codex review, and refusal restudy of fitting findings. |
| `hybrid` | Keep both workflow references active and preserve their distinct objectives, State lifecycles, evidence, and review checks. |

#### Current and planned references

```text
brainx-modeling-loop/references/
├── mechanism-comparison.md
├── paper-reproduction.md
├── multiscale-coupling.md
├── training-workflow.md
├── parameter-fitting-workflow.md
│   └── parameter-fitting-workflow/
│       └── scripts/fitting_hh_neuron.py
├── run-experiment.md
├── monitor-experiment.md
└── visualization-workflow.md        # optional future mechanics; root routes to brainx-visualization
```

Keep experiment-execution and visualization mechanics out of the root skill. Route
paper/code reproduction during step 0 to `references/paper-reproduction.md` for source reconciliation, complete analysis contracts and later source-informed reanalysis. Route
step 4 to `references/run-experiment.md` and then `references/monitor-experiment.md`; keep the review contract only in
`mcp-servers/codex/system-prompt.md`; the MCP adapter injects it into fresh and resumed `codex`
calls. Keep the exact `mcp__codex__codex` invocation and required artifact-path
packet in the step-5 skill body. Require an explicit MCP tool timeout long enough
for full artifact review and automatic MCP tool approval in non-interactive
Codex hosts, require the reviewer to return only a Markdown document in
`content`, and have the calling agent save it verbatim as
`reviews/iteration-<N>.md` before classification. Retain `threadId` only for
reviewer-context follow-up. Until a configured MCP server exists, step 5 remains
blocked, diagnostic closure still produces the status report and figure
manifest, and memory preserves the last completed artifacts.

Keep model construction and train-step mechanics in the owning package skills.
Keep the experimental contract, mechanical gates, run discipline, evidence,
and essential Braintools component choices in `training-workflow.md`; consolidate
its package and reference routes at the end. Route loss, optimizer,
initialization, preprocessing, surrogate, and cognitive-task details to the
active package's Braintools references. Treat Trainer as optional execution
boilerplate after the package-owned step passes the workflow's mechanical gates.
Route large temporal workloads to BrainTrace only when sequence-length-dependent
BPTT activation memory is the bottleneck and an eligibility-trace estimator is
scientifically acceptable.

#### Experiment execution workflow references

##### Purpose and boundary

- Runner boundary: preflight, freeze, and launch one BrainX run on a declared CPU or NVIDIA GPU target, locally or through an already configured remote environment.
- Monitor boundary: inspect liveness and health, stop safely, retry transient failures, collect artifacts, and report mechanical status after launch.
- Activate `run-experiment.md` for launch, checkpoint resume, or CPU/GPU execution selection. Activate `monitor-experiment.md` when a run handle or directory already exists.
- Do not own scientific design, tuning, result acceptance, package installation, paid provisioning, or performance rewrites.
- Primary path: classify new/resume/monitor -> select the matching reference -> verify the coherent BrainX environment -> run target-device smoke -> freeze an immutable snapshot -> launch -> monitor -> collect -> report mechanical status.

##### Underlying mental model

- A run snapshot binds one specification, code/data identity, coherent BrainX release tuple, BrainState environment, device, precision, seed policy, command, and expected artifact set to one immutable run ID.
- A compute target binds process-level JAX selection to the matching BrainState platform before import; device visibility is evidence, not consent or successful selection.
- `smoke`, `production`, and `replication` are distinct run levels with separate run IDs and gates.
- `done` records mechanical completion and never means scientifically accepted.

##### Canonical workflow

1. Read the locked specification and project instructions; recover the exact interpreter, entry point, config, inputs, outputs, target, precision, seeds, estimate, and stop/retry limits.
2. Verify the intended BrainX meta-package environment and route incompatibility to `brainx-install` without changing it.
3. Select CPU or CUDA before import, inspect resources, verify `jax.default_backend()` and `jax.devices()`, and reconcile the BrainState platform.
4. Freeze and run a reduced smoke witness under its own run ID on the declared target backend.
5. Freeze `RUN_SPEC.md`, `config.json`, code/data/environment hashes, exact command, expected artifacts, and checkpoint provenance under a separate production or replication run ID.
6. Launch through the project's established process manager or scheduler and verify liveness, logs, device use, and early artifacts.
7. Open `monitor-experiment.md`; monitor only machine state and predeclared health signals, stop deterministic invalidity, wait on noisy evidence, retry transient faults only under a new linked run ID and within budget, then collect artifacts and report `done`, `failed`, or `stopped`.

##### CPU/GPU decision boundary

| Target | Use when | Critical rule |
|---|---|---|
| CPU | Small smoke/debug workloads, modest simulations, or a warm workload whose accelerator overhead is not justified | Set and verify the CPU backend before import; CPU smoke does not satisfy a CUDA smoke gate. |
| NVIDIA GPU | A compatible vectorized workload and memory estimate justify CUDA | Bind the selected physical GPU before import, verify JAX sees CUDA, and fail on CPU fallback. |
| Multiple GPUs | Independent runs or a validated sharded program require them | Give independent runs separate IDs/devices; route sharding and State semantics to `brainx-acceleration`. |

Do not use PyTorch MPS checks for BrainX. Official BrainX extras are CPU, CUDA 12, CUDA 13, and TPU; route environment changes to `brainx-install`. Keep existing telemetry optional and read-only from the runner; do not inject W&B or another dependency during launch.

##### Reference boundary

Keep all environment, CPU/GPU, provenance, immutable-run, remote-launch, and
checkpoint-resume decisions in `skills/brainx-modeling-loop/references/run-experiment.md`.
After launch, open only `skills/brainx-modeling-loop/references/monitor-experiment.md`
for liveness, health, stop, retry, collection, and reporting decisions.

##### Boundaries and common failures

- Scientific configuration changed after launch or during retry.
- CPU fallback accepted after a CUDA failure.
- Visible or idle hardware treated as user selection.
- Individual BrainX/JAX dependencies installed on the run host.
- Multiple default-preallocating JAX processes launched on one GPU without a memory plan.
- Remote sync omitted configs, metadata, modules, or data manifests.
- Checkpoint deserialization treated as continuation compatibility.
- Failed artifacts overwritten or a paid instance destroyed before verified collection and authorization.
- Process completion, interim metric direction, or a best seed treated as scientific acceptance.

#### Parameter-fitting workflow reference

##### Purpose and boundary

- Boundary: own inverse-problem design, gradient or derivative-free estimator selection, parameter recovery, identifiability, and predictive validation around a routed BrainX simulator.
- Activate when observed data are used to estimate BrainCell, BrainSpike, BrainMass, or multiscale model parameters.
- Use `references/parameter-fitting-workflow.md` as active coverage through `brainx-modeling-loop` steps 2-5 for `parameter-fitting` and the fitting part of `hybrid`.
- Route model equations, construction, simulation, and observations to the selected package skills; route task-training discipline to the modeling loop's training reference.

##### Underlying mental model

- A parameter map binds each inference coordinate to one named BrainX value, physical unit, valid domain, transform, and reporting meaning.
- A BrainX simulator is the generative model; fitted parameter State persists for one candidate while independent runtime State follows a declared reset policy.
- An observation model maps latent BrainX output into the measured signal, protocol, axes, sampling, preprocessing, and units.
- An estimator minimizes the declared BrainX objective through a gradient or bounded derivative-free backend.
- Exact-pipeline recovery determines whether a fitted parameter may support mechanistic interpretation under the tested protocol.

##### Canonical workflow

1. Open `brainx-general-guard`, select every represented biological scale, and study the owning package skills and fitting-related examples.
2. Lock the parameter, data, protocol, observation, objective, estimator, budget, and validation contracts.
3. Build one tested parameter boundary and one candidate evaluation with explicit units and State reset.
4. Select gradient or derivative-free fitting from the complete simulator-to-objective path.
5. Test nominal, boundary, invalid, stochastic, gradient, and candidate-batch behavior.
6. Inspect sensitivity and run exact-pipeline recovery before fitting observed data.
7. Gate each parameter as interpretable, weakly identified, or non-identifiable under the protocol.
8. Fit observed data, preserve every run, and evaluate held-out predictive behavior.
9. Return the fitting contract, mechanics, recovery, estimation, predictive, provenance, and claim-boundary artifacts.

##### Package routing

| Route | Need | Crafting sources |
|---|---|---|
| `skills/brainx-modeling-loop/references/parameter-fitting-workflow/scripts/fitting_hh_neuron.py` | Study the complete custom BrainCell HH candidate-evaluation and Nevergrad composition | Official BrainCell `SC01_fitting_a_hh_neuron.py`; requires its upstream trace CSVs and current-API reconciliation |
| `skills/package-skills/braincell/references/braintools/input-current.md`, `metric.md`, and `optimizer.md` | Select generated cellular protocols, standard losses, and BrainTools fitting backends before accepting custom or generic infrastructure | Shared BrainTools input, metric, and optimization sources copied into the self-contained BrainCell skill |
| `skills/package-skills/brainmass/references/fitting-with-objectives-api.md` | Select the owning BrainMass `Fitter` interface, objective, backend, callback, or result field | BrainMass orchestration, gradient fitting, gradient-free fitting, and custom-objective sources |
| Active package's BrainState and Braintools routes | Differentiate a custom stateful rollout, constrain parameters, or select metric and optimizer families | BrainState autodiff and parameter sources plus BrainTools metric and optimizer sources |

##### Boundaries and common failures

- Latent State fitted directly to measured data without an observation model.
- Unit-bearing parameters flattened without a tested name, order, unit, and transform map.
- Fitted State reset between candidates or runtime State carried across independent candidates.
- Gradient-free fitting selected before the valid gradient path is ruled out.
- A missing optional Nevergrad dependency treated as permission to bypass another suitable BrainTools optimizer.
- Generic optimization, metrics, input generation, or integration used without a recorded BrainTools capability gap and parity evidence.
- Recovery uses an easier protocol than observed data or omits failed fits.
- Predictive fit or optimizer convergence treated as identifiability.
- Bounds, summaries, exclusions, weights, or recovery criteria changed after observed outcomes.

### brainunit

#### Purpose

- Boundary: enforce physical-quantity, dimensional, conversion, and external-library boundary safety.
- Activate for voltage, current, time, conductance, capacitance, length, concentration, unit errors, dimensional mismatches, or suspicious bare values.


#### Essential Concepts
- brainunit provides physical units and unit-aware mathematical system in JAX for general AI-driven scientific computing.
- Deep integration with JAX, providing comprehensive support for modern AI framework features including automatic differentiation (autograd), just-in-time compilation (JIT), vectorization, and parallel computation
- Strict physical unit type checking and dimensional inference system, detecting unit inconsistencies during compilation
- Dimension matching, Units are tracked automatically. Incompatible operations raise errors.
- Creating quantities
- Arithmetic with units
- Unit conversion
- Quantity attributes
- `brainunit.math` functions
- Physical constants
- JAX transformations: `jit`, `vmap`, `grad`
- Unit validation with `@check_units`
- BrainUnit represents all units using seven irreducible SI dimensions—length, mass, time, electric current, temperature, amount of substance, and luminous intensity—and derives other units by combining their dimension exponents.
- brainunit generates standard names for units, combining the unit name (e.g. “siemens”) with a prefixes (e.g. “m”), and also generates squared and cubed versions by appending a number. For example, the units “msiemens”, “siemens2”, “usiemens3” are all predefined. look up the prefix in the prefix-library

#### Canonical Workflow Scripts Included in the Skill

1. Create different kinds of quantities: scalars, arrays, or direct construction.
2. Arithmetic with units: addition, multiplication, and division.
3. Arithmetic requires dimension matching.
4. Unit conversion with `to_decimal()`.
5. Quantity attributes from one initialization.
6. `brainunit.math` functions.
7. Physical constants.
8. JAX transformation examples.
9. Unit validation with `@check_units`.

#### Reference Routing

```text
brainunit/
├── quantity-inspection-and-conversion.md
├── array-creation.md
├── array-mechanics.md
├── math-function-library.md
├── unit-structure-and-definition.md
├── typing.md
├── prefix-library.md
└── physical-constant-library.md
```

| Reference | Scope | Sources |
|---|---|---|
| `skills/package-skills/brainunit/references/array-creation.md` | Create unit-aware arrays from scalars, sequences, ranges, shapes, grids, and existing arrays; generate filled, identity, diagonal, triangular, and template-shaped arrays with explicit units and dtypes | [Array Creation](https://brainx.chaobrain.com/brainunit/unit_operations/array_creation.html), with array constructors from the [brainunit.math API](https://brainx.chaobrain.com/brainunit/apis/brainunit.math.html) |
| `skills/package-skills/brainunit/references/array-mechanics.md` | Inspect array identity and metadata; index, slice, functionally update, reshape, flatten, squeeze, transpose, broadcast, concatenate, split, stack, repeat, and convert array backends; perform high-level named-axis transformations | Array properties, methods, functional updates, and backend conversion from the [Quantity API](https://brainx.chaobrain.com/brainunit/apis/generated/brainunit.Quantity.html), structural array operations from the [brainunit.math API](https://brainx.chaobrain.com/brainunit/apis/brainunit.math.html), and axis rearrangement and repetition from [Einstein Operations](https://brainx.chaobrain.com/brainunit/unit_operations/einstein_operations.html) |
| `skills/package-skills/brainunit/references/quantity-inspection-and-conversion.md` | Inspect quantity mantissas, units, dimensions, compatibility, and convert or extract values in compatible units | [Unit Conversion](https://brainx.chaobrain.com/brainunit/physical_units/conversion.html), with selected inspection and conversion methods from the [Quantity API](https://brainx.chaobrain.com/brainunit/apis/generated/brainunit.Quantity.html) |
| `skills/package-skills/brainunit/references/math-function-library.md` | Choose mathematical functions by unit semantics: dimensionless-input, unit-preserving, unit-changing, reduction, contraction, comparison, boolean, and index-returning operations | [brainunit.math API](https://brainx.chaobrain.com/brainunit/apis/brainunit.math.html), excluding array creation and structural array manipulation covered by `array-mechanics.md`, with reduction and contraction semantics from [Einstein Operations](https://brainx.chaobrain.com/brainunit/unit_operations/einstein_operations.html) |
| `skills/package-skills/brainunit/references/unit-structure-and-definition.md` | Inspect unit structure, compare dimensions and scales, combine units, and define named, derived, or scaled custom units | [Unit API](https://brainx.chaobrain.com/brainunit/apis/generated/brainunit.Unit.html), with canonical unit-composition and custom-definition workflows from [Combining and Defining Unit](https://brainx.chaobrain.com/brainunit/advanced_tutorials/combining_and_defining.html) |
| `skills/package-skills/brainunit/references/typing.md` | Use physical-type utilities, core quantity/unit/dimension type aliases, pre-built physical-dimension aliases, and runtime unit validation | [`brainunit.typing` API](https://brainx.chaobrain.com/brainunit/apis/brainunit.typing.html) |
| `skills/package-skills/brainunit/references/physical-constant-library.md` | Find and use predefined unit-aware physical constants, including their names, values, dimensions, and canonical units | [Physical Constants](https://brainx.chaobrain.com/brainunit/physical_units/constants.html) |
| `skills/package-skills/brainunit/references/prefix-library.md` | Find predefined SI base and derived units, understand BrainUnit unit naming, and apply supported prefix symbols and scales | [Standard Units](https://brainx.chaobrain.com/brainunit/physical_units/standard_units.html), including generated prefixed unit names |

#### Boundaries and Common Failures

- Bare physical values passed into BrainCell.
- Premature `.mantissa` extraction.
- `jnp` operations used where units must survive.
- Incompatible dimensions “fixed” by stripping units.
- Missing target unit at raw-array boundaries.
- Using this skill for State, simulation, or training architecture.

---

### brainstate

#### Purpose

- Boundary: own BrainState mutable State, Module graphs, state collection, initialization, transformations, randomness, and general stateful training structure.
- Activate for `State`, `.value`, `ParamState`, `HiddenState`, Modules, graph traversal, lifecycle operations, state-aware `jit`/`grad`/`vmap`, or BrainState training.
- Primary path: classify State roles → construct Modules → register State/children → initialize → transform → validate State and outputs.
- Advanced branches: training, dynamics, randomness, parameter constraints, model graphs, diagnostics, interop, layers, acceleration.

#### Essential Concepts

##### 1. States

- `State` is BrainState's mutation boundary. It encapsulates model values that change over time.
- A `State` can wrap Python scalars, arrays, `jax.Array` values, dictionaries, lists, or any stable PyTree structure. Its value remains mutable after compilation.
- Read and write State through `.value`.
- Core State features:
  1. **Mutable after compilation** — State values can be updated inside JIT-compiled functions.
  2. **Type and shape safety** — State enforces consistent types and shapes.
  3. **JAX integration** — State works with state-aware JAX transformations.
- Choose the appropriate subclass: `ParamState`, `HiddenState`, `ShortTermState`, or `LongTermState`.
- Distinguish `nn.Param` from `ParamState`; use `nn.Param` when parameter constraints are required.

##### 2. Modules

- `brainstate.nn.Module` is the base class for BrainState modules. A Module holds State and child Modules as attributes.
- A model forms a tree of nested Modules with State objects at the leaves.
- Assign State and child Modules to attributes for automatic registration, then collect trainable parameters with `model.states(brainstate.ParamState)`.
- Core Module features:
  1. **Automatic state management** — State and child Modules are registered and collected automatically.
  2. **Clean abstractions** — related State and computation stay encapsulated.
  3. **Reusability** — Modules can be constructed once and reused.
  4. **Composability** — simple Modules combine into larger model graphs.
- Modules also support State inspection, pretty printing, and integration with BrainState transformations.

##### 3. Size Inference and Composition

- Every `brainstate.nn.Module` has `in_size` and `out_size` properties describing data shape without the batch dimension.
- When `in_size` is known, the Module can infer `out_size` automatically.
- In `Sequential` composition, one layer's output size becomes the next layer's input size.
- Use `.desc()` to create a layer descriptor that is instantiated when its input size becomes available.

##### 4. Simulation environment

- Put run-level settings such as `dt`, `fit`, time, precision, and platform in `brainstate.environ`, not in model State or every Module signature.
- Prefer `context()` for scoped simulation, training, and evaluation settings; use `set()` only for intentional persistent defaults.
- Read settings with `get()` or typed accessors such as `get_dt()`.
- Use a separate `EnvironmentState` only when a configuration must be isolated from the default environment.

##### 5. State-Aware Transformations and Randomness

- Write ordinary code that reads and writes `.value`, then wrap the complete operation in `brainstate.transform`; do not apply raw `jax.jit`, `jax.grad`, or `jax.vmap` to stateful code.
- `brainstate.transform` mirrors the JAX transformation API with state-aware `jit`, `grad`, and mapping APIs that track the State objects a model reads and writes. Use `vmap` with State-instance `in_states`/`out_states`; use `vmap2` with filter-based `state_in_axes`/`state_out_axes` and output-axis inference.
- Use `brainstate.random.DEFAULT` and explicit seeding for reproducible stochastic workflows.
- Prefer whole-step JIT, gradient, and batching transformations over fragmented transforms.

#### Canonical Workflow Scripts Included in the Skill

1. Create State Values and PyTree State
2. State Subclasses and Parameter Choice
3. The Default `RandomState` illustration
4. Seed Management and Reproducibility
5. Add State to a Module
6. Using Basic Pre-built Neural-Network Layers
7. Environment-Scoped Time-Indexed Simulation
8. Minimal State-Aware JIT
9. Minimal Gradient and Parameter Update
10. Composed Training-Step Transform
11. Minimal `vmap`

#### Reference Routing

```text
brainstate/
├── state-graph-operations.md
├── state_utilities.md
├── collective_operations.md
├── extension_mechanisms_Mixin_Hooks.md
├── model-interop-and-migration.md
├── prebuilt-layer-library.md
├── prebuilt-activation-library.md
├── size-inference-variations.md
├── simulation-environment.md
├── parameter-constraints-regularization.md
│   └── parameter-transforms-regularizers-catalog.md
├── transformation-jit-expansion.md [shared]
├── transformation-grad-expansion.md [shared]
├── transformation-vmap-expansion.md
├── brainstate-control-flow-patterns.md [shared]
├── randomness-and-reproducibility.md
├── brainstate-transformed-diagnostics.md
└── braintools-optimizer-reference.md [BrainState training lifecycle]
```

##### First-layer references

| Canonical reference | Need | Crafting source |
|---|---|---|
| `skills/package-skills/brainstate/references/state-graph-operations.md` | Find, extract, split, replace, and reconstruct State graphs | [JIT tutorial](https://brainx.chaobrain.com/brainstate/tutorials/transformations/01_jit_and_compilation.html), [graph API](https://brainx.chaobrain.com/brainstate/apis/graph.html), [graph editing how-to](https://brainx.chaobrain.com/brainstate/how_to/inspect_and_edit_state_graph.html) |
| `skills/package-skills/brainstate/references/model-interop-and-migration.md` | Flax/Equinox interop and PyTorch migration | [Interop API](https://brainx.chaobrain.com/brainstate/apis/interop.html), [Flax/Equinox how-to](https://brainx.chaobrain.com/brainstate/how_to/interoperate_with_flax_equinox.html), [PyTorch migration](https://brainx.chaobrain.com/brainstate/how_to/migrate_from_pytorch.html) |
| `skills/package-skills/brainstate/references/state_collections_and_utilities.md` | Filter, organize, freeze, flatten, configure, and print nested collections | [Utility Toolkit](https://brainx.chaobrain.com/brainstate/how_to/filter_and_organize_states.html) |
| `skills/package-skills/brainstate/references/collective_model_operations.md` | Initialize, reset, invoke methods, batch lifecycle operations, and restore model-wide State | [Collective Operations](https://brainx.chaobrain.com/brainstate/how_to/collective_operations.html) |
| `skills/package-skills/brainstate/references/extension_mechanisms.md` | Mixins, descriptors, runtime modes, and State hooks | [Mixin System](https://brainx.chaobrain.com/brainstate/how_to/custom_states_and_mixins.html), [State Hooks](https://brainx.chaobrain.com/brainstate/how_to/state_hooks.html) |
| `skills/package-skills/brainstate/references/size-inference-variations.md` | Canonical `ComplexNet` composition with `Sequential` / `.desc()`, convolution size formulas and edge cases, pooling reduction, and flatten-size inference | [Common layers tutorial](https://brainx.chaobrain.com/brainstate/tutorials/core/03_common_layers.html) |
| `skills/package-skills/brainstate/references/simulation-environment.md` | Scoped and nested run settings, persistent defaults, time and fit semantics, precision and platform controls, isolated `EnvironmentState` workflows, and environment-driven one-step exponential-Euler integration | [Time and Environment](https://brainx.chaobrain.com/brainstate/concepts/time_and_environment.html), [`brainstate.environ` API](https://brainx.chaobrain.com/brainstate/apis/environ.html), [`brainstate.nn.exp_euler_step` API](https://brainx.chaobrain.com/brainstate/apis/generated/brainstate.nn.exp_euler_step.html) |
| `skills/package-skills/brainstate/references/brainstate/parameter-constraints-regularization.md` | Operational `nn.Param` workflow: constrained forward values, explicit loss integration, common transforms and penalties, prior reset, and `nn.Const` | [parameter model](https://brainx.chaobrain.com/brainstate/concepts/the_parameter_model.html), [parameters tutorial](https://brainx.chaobrain.com/brainstate/tutorials/core/05_parameters_transforms_regularization.html), [constraint/regularization how-to](https://brainx.chaobrain.com/brainstate/how_to/constrain_and_regularize_parameters.html) |
| `skills/package-skills/brainstate/references/brainstate/randomness-and-reproducibility.md` | Independent streams, mapped randomness, direct key control, exact replay, dropout/noise, and checkpointed RNG State | [Randomness tutorial](https://brainx.chaobrain.com/brainstate/tutorials/core/08_randomness.html), [random API](https://brainx.chaobrain.com/brainstate/apis/random.html) |
| `skills/package-skills/brainstate/references/libraries/prebuilt-layer-library.md` | Full layer catalog | [Linear API](https://brainx.chaobrain.com/brainstate/apis/nn/linear.html), [convolution API](https://brainx.chaobrain.com/brainstate/apis/nn/conv.html), [normalization API](https://brainx.chaobrain.com/brainstate/apis/nn/normalization.html), [pooling API](https://brainx.chaobrain.com/brainstate/apis/nn/pooling.html), [padding API](https://brainx.chaobrain.com/brainstate/apis/nn/padding.html), [dropout API](https://brainx.chaobrain.com/brainstate/apis/nn/dropout.html) |
| `skills/package-skills/brainstate/references/libraries/prebuilt-activation-library.md` | Activation functions and normalization selection | [Activation API](https://brainx.chaobrain.com/brainstate/apis/nn/activation.html) |
| `skills/package-skills/brainstate/references/brainstate/transformation-jit-expansion.md` | State write-back, cache/static args, compilation boundaries, and benchmarking | [JIT and Compilation](https://brainx.chaobrain.com/brainstate/tutorials/transformations/01_jit_and_compilation.html), [Transformation Essentials](https://brainx.chaobrain.com/brainstate/tutorials/core/06_transformations_essentials.html) |
| `skills/package-skills/brainstate/references/brainstate/transformation-grad-expansion.md` | Autodiff, differentiable simulation, fitting, `return_value`, and `has_aux` | [Autodiff](https://brainx.chaobrain.com/brainstate/tutorials/transformations/02_autodiff.html), [Training and Metrics](https://brainx.chaobrain.com/brainstate/tutorials/core/07_training_and_metrics.html), [Parameters tutorial](https://brainx.chaobrain.com/brainstate/tutorials/core/05_parameters_transforms_regularization.html) |
| `skills/package-skills/brainstate/references/brainstate/transformation-vmap-expansion.md` | State axes, ensembles, sweeps, stochastic vmap, `in_states`, and `out_states` | [Vectorization](https://brainx.chaobrain.com/brainstate/tutorials/transformations/03_vectorization.html), [Randomness](https://brainx.chaobrain.com/brainstate/tutorials/core/08_randomness.html) |
| `skills/package-skills/brainstate/references/brainstate/brainstate-control-flow-patterns.md` | Transform-safe loops, scans, branches, checkpointed control flow, and memory-efficient training through long rollouts | [Control Flow](https://brainx.chaobrain.com/brainstate/tutorials/transformations/05_control_flow.html), [long-rollout checkpoint training](https://brainpy.readthedocs.io/state/howto/train-long-rollouts-checkpoint.html) |
| `skills/package-skills/brainstate/references/brainstate/brainstate-transformed-diagnostics.md` | Runtime checks, transformed debugging, NaN/Inf checks, callbacks, traced values, and recurring failure diagnosis | [Error Handling and Checks](https://brainx.chaobrain.com/brainstate/tutorials/transformations/06_error_handling_and_checks.html), [Debugging](https://brainx.chaobrain.com/brainstate/tutorials/transformations/07_debugging.html) |
| `skills/package-skills/brainstate/references/braintools-optimizer-reference.md` | Choose an optimizer or scheduler, register trainable State, and preserve optimizer State across steps and checkpoints | [BrainTools optimization API](https://brainx.chaobrain.com/braintools/apis/optim.html), [BrainState training tutorial](https://brainx.chaobrain.com/brainstate/tutorials/core/07_training_and_metrics.html) |
| `skills/brainx-acceleration/SKILL.md` | Performance, batching, sweeps, memory, GPU, and multi-device work | The acceleration skill plus the transform sources it conditionally opens |

##### Nested parameter

`skills/package-skills/brainstate/references/brainstate/parameter-constraints-regularization.md` owns the operational workflow and alone selects this exhaustive API-family child:

| Nested child | Need | Crafting source |
|---|---|---|
| `skills/package-skills/brainstate/references/brainstate/parameter-transforms-regularizers-catalog.md` | Exact transform signatures plus transform and regularizer selection by domain or modeling intent | [parameter-container API](https://brainx.chaobrain.com/brainstate/apis/nn/parameters.html), [regularization API](https://brainx.chaobrain.com/brainstate/apis/nn/parameters.html#standard-regularizations), parameters tutorial, constraint how-to |

#### Script References

`skills/package-skills/brainstate/scripts/lif_neuron_model.py`

Source: [State and PyTrees](https://brainx.chaobrain.com/brainstate/tutorials/core/01_state_and_pytrees.html)  
Role: State-role combination with explicit `.value` updates.  
Location: Direct skill script.

`skills/package-skills/brainstate/scripts/modern_cnn.py`

Source: [Activations and normalization](https://brainx.chaobrain.com/brainstate/tutorials/core/04_activations_and_normalization.html)  
Role: Full Module composition with convolution, normalization, pooling, dropout, and dense layers.  
Location: Direct skill script selected through the prebuilt-layer/activation branch.

`skills/package-skills/brainstate/scripts/resnet.py`

Source: Not recorded in the current file; source must be established before treating it as canonical.  
Role: Residual Modules and dynamic child registration.  
Location: Direct skill script.



#### Boundaries and Common Failures

- Mutating raw Python attributes inside transformed code.
- State accessed without `.value`.
- Accidental State PyTree restructuring.
- All State types collected as trainable.
- `nn.Param`, `ParamState`, and `nn.Const` conflated.
- Child Modules not registered on attributes.
- Raw `jax.jit`/`grad`/`vmap` applied to State.
- Tiny operations compiled instead of stable whole steps.
- Blueprint references treated as exact API documentation.
- Dynamics or SNN tasks bypassing the dynamics parent.
- Advanced RNG opened before the normal seed-and-`brainstate.random` path.

---

### braincell

#### Purpose

- Boundary: own biologically detailed conductance-based or Hodgkin-Huxley modeling from channels and single cells to networks with spatially placed synapses.
- Activate when cellular biophysics is explicitly represented. Activate alone for cell studies or with BrainSpike and/or BrainMass when cellular mechanisms participate in a multiscale model.
- Primary path: choose `SingleCompartment` or `Cell` → declare mechanisms and geometry → initialize → simulate → validate voltage, spikes, or recorded observables.
- Advanced branches: area scaling, mixed-ion adaptation, channel/ion libraries, solver catalog, and detailed multicompartment morphology.

#### Essential Concepts

- `SingleCompartment` versus morphology-based `Cell`
- braincell.SingleCompartment collapses the morphology and discretization layers — there is exactly one compartment — and exposes ions and channels added imperatively in __init__.
- braincell.Cell uses the full declaration-to-runtime pipeline: wrap a Morphology, discretize it into CVs, paint density mechanisms onto regions, place point mechanisms at locsets, declare named recordings, initialize, and run for samples.

```text
Direct model declaration
    ↓
Dynamical state and differential equations
    ↓
braincell.quad integration
    ↓
Updated states and spike detection
```

#### Multicompartment Modeling Lifecycle

```text
┌──────────────────────────────────────────────────────────────────┐
│ Declaration (what to model)                                      │
│   • Morphology          geometry: branches, radii, tree           │
│   • mech.*              channels, ions, clamps, synapses          │
│   • filter.*            regions and locsets (where)               │
└──────────────────────────────────────────────────────────────────┘
                                │
                         paint / place
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│ Discretization (_cv)                                             │
│   • CV                  one isopotential control volume           │
│   • CVPolicy            how many CVs each branch gets             │
└──────────────────────────────────────────────────────────────────┘
                                │
                              build
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│ Runtime (_compute)                                               │
│   • PointTree           execution graph over CVs                  │
│   • CellRuntimeState    frozen, JAX-friendly state                │
└──────────────────────────────────────────────────────────────────┘
                                │
                              step
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│ Integration (quad)                                               │
│   • DiffEqModule        defines f(t, y)                           │
│   • solver              advances y by dt                         │
└──────────────────────────────────────────────────────────────────┘
```

- Declaration is pure data. A braincell.mech Channel or Ion knows nothing about JAX, time, or state,
- Integration advances the state in time using a solver from solverlibrary.md
- `size` as independent batch/population dimension inside the super().__init__(size, solver=solver). solver names the integrator
- Must use BrainUnit quantities.
- HHTypedNeuron is the abstract base class
- Ion&channels, Match each channel's `root_type`
- Choose Fixed ions when reversal potential is constant
#### Simulation techniques
- Use `braincell.Network` for detailed cells connected through spatially placed synapses. Open BrainSpike too when a point-neuron population is explicitly represented.
- For an explicit timestamped rollout, set the simulation environment with `brainstate.environ.context()` and run `brainstate.transform.for_loop(step, times)`.
- Brainunit math functions that help with array: u.math.arange u.math.squeeze(), recommend to use
- When to use `MixIons`
- Solver choice.

#### Canonical workflows included in the root skill

1. Build and run a single-compartment HH cell.
2. Build and run a morphology-based multicompartment cell.

#### Reference Routing

```text
braincell/
├── skills/package-skills/brainevent/SKILL.md [shared skill]
├── area-scaled-hh-pattern.md
├── braincell-custom-ion-channel-authoring.md
├── braintools/
│   ├── input-current.md
│   ├── metric.md
│   └── optimizer.md
├── channel-library.md
├── ion-library.md
├── mixions-for-adaptation.md
├── solver-library-with-effects.md
├── multicompartment/
│   ├── multicompartment-cell-workflow.md
│   ├── braincell-manual-morphology-construction.md
│   ├── cv-policy-reference.md
│   ├── filter-function-library.md
│   ├── morphology-io-loading-validation.md
│   ├── network-workflow.md
│   ├── probe-reference.md
│   └── topology-building-and-visualization.md
└── scripts/
    ├── calcium_channel_gating.py
    ├── cell_multicompartment_reference.py
    ├── channel_ablation.py
    ├── fi_curve.py
    ├── hh_neuron_basics.py
    ├── spike_frequency_adaptation.py
    ├── t_current_rebound.py
    └── thalamic_neurons.py
```

##### First-hop references

| Canonical reference | Need | Crafting source |
|---|---|---|
| `skills/package-skills/braincell/references/area-scaled-hh-pattern.md` | Density-to-total conversion for capacitance, conductance, current, and cell area | The current skill's density-versus-total P0 rule and the existing extracted area-scaled pattern |
| `skills/package-skills/braincell/references/braincell-custom-ion-channel-authoring.md` | Custom channel/ion extension after built-ins are exhausted | [Ions and channels concept](https://brainx.chaobrain.com/braincell/concepts/ions_channels.html), [channel tutorial](https://brainx.chaobrain.com/braincell/tutorials/channel.html), [extending BrainCell](https://brainx.chaobrain.com/braincell/developer/extending.html) |
| `skills/package-skills/braincell/references/braintools/input-current.md` | Unit-aware current sections, pulses, waveforms, and stochastic cellular stimulation | [Input-current API](https://brainx.chaobrain.com/braintools/apis/input.html) |
| `skills/package-skills/braincell/references/braintools/metric.md` | Standard waveform losses and neuroscience metrics for cellular fitting and trace evaluation | [Loss API](https://brainx.chaobrain.com/braintools/apis/metric.html), [analysis API](https://brainx.chaobrain.com/braintools/apis/analysis.html) |
| `skills/package-skills/braincell/references/braintools/optimizer.md` | Gradient optimizers plus standalone SciPy and Nevergrad fitting boundaries | [Optimization API](https://brainx.chaobrain.com/braintools/apis/optim.html) and optimization tutorials |
| `skills/package-skills/braincell/references/channel-library.md` | Built-in channel families, dependencies, selection, and the built-in-versus-custom boundary | [Ions and channels concept](https://brainx.chaobrain.com/braincell/concepts/ions_channels.html), [channel tutorial](https://brainx.chaobrain.com/braincell/tutorials/channel.html), [channel API](https://brainx.chaobrain.com/braincell/apis/braincell.channel.html), [channel ablation](https://brainx.chaobrain.com/braincell/examples/channel_ablation.html), and [adaptation example](https://brainx.chaobrain.com/braincell/examples/spike_frequency_adaptation.html) |
| `skills/package-skills/braincell/references/ion-library.md` | Built-in ions, fixed/InitNernst/dynamic choices, concentration dynamics, and `MixIons` | [Ions and channels concept](https://brainx.chaobrain.com/braincell/concepts/ions_channels.html), [ion tutorial](https://brainx.chaobrain.com/braincell/tutorials/ion.html), and [ion API](https://brainx.chaobrain.com/braincell/apis/braincell.ion.html) |
| `skills/package-skills/braincell/references/mixions-for-adaptation.md` | Adaptation, controlled AHP ablation, quiet-baseline checks, parameter provenance, rebound, dynamic calcium, and `MixIons(k, ca)` composition | [Adaptation](https://brainx.chaobrain.com/braincell/examples/spike_frequency_adaptation.html), [channel ablation](https://brainx.chaobrain.com/braincell/examples/channel_ablation.html), [F-I curve](https://brainx.chaobrain.com/braincell/examples/fi_curve.html), [T-current rebound](https://brainx.chaobrain.com/braincell/examples/t_current_rebound.html), and [thalamic neurons](https://brainx.chaobrain.com/braincell/examples/thalamic_neurons.html) |
| `skills/package-skills/braincell/references/multicompartment/multicompartment-cell-workflow.md` | Complete advanced morphology path and exclusive selector for CV, filter, recording, topology, IO, and manual-construction references | [Cell tutorial](https://brainx.chaobrain.com/braincell/tutorials/cell.html) |
| `skills/package-skills/braincell/references/multicompartment/network-workflow.md` | Named populations, spatial synapse connections, event sources, and network results | [BrainCell 0.2.0 Network API](https://github.com/chaobrain/braincell/blob/v0.2.0/docs/design/network/current/api.md) |
| `skills/package-skills/braincell/references/solver-library-with-effects.md` | Integrator names, cable/composite solvers, speed/accuracy guidance, and numerical effects | [Integration concept](https://brainx.chaobrain.com/braincell/concepts/integration.html), [integration API](https://brainx.chaobrain.com/braincell/apis/integration.html), [solver guide](https://brainx.chaobrain.com/braincell/integration/solvers.html), [advanced integration](https://brainx.chaobrain.com/braincell/integration/advanced.html), and [integration-methods example](https://brainx.chaobrain.com/braincell/examples/integration_methods.html) |

##### Multicompartment-exclusive references

Open these only from `skills/package-skills/braincell/references/multicompartment/multicompartment-cell-workflow.md`.

| Exclusive reference | Need | Crafting source |
|---|---|---|
| `skills/package-skills/braincell/references/multicompartment/braincell-manual-morphology-construction.md` | Manual topology creation before `Cell` construction | [Morphology concept](https://brainx.chaobrain.com/braincell/concepts/morphology.html), [morphology tutorial](https://brainx.chaobrain.com/braincell/tutorials/morphology.html), and [Cell tutorial](https://brainx.chaobrain.com/braincell/tutorials/cell.html) |
| `skills/package-skills/braincell/references/multicompartment/cv-policy-reference.md` | CV policy selection, discretization effects, resolution, and cost | [Discretization concept](https://brainx.chaobrain.com/braincell/concepts/discretization.html) and [Cell tutorial](https://brainx.chaobrain.com/braincell/tutorials/cell.html) |
| `skills/package-skills/braincell/references/multicompartment/filter-function-library.md` | Region and locset selection for mechanisms, recordings, and clamps | [Filter tutorial](https://brainx.chaobrain.com/braincell/tutorials/filter.html) and [filter API](https://brainx.chaobrain.com/braincell/apis/filter.html) |
| `skills/package-skills/braincell/references/multicompartment/morphology-io-loading-validation.md` | SWC, ASC, NeuroML2, NeuroMorpho, validation, checkpoints, and post-load checks | [IO overview](https://brainx.chaobrain.com/braincell/file_formats/overview.html), [SWC](https://brainx.chaobrain.com/braincell/file_formats/swc.html), [ASC](https://brainx.chaobrain.com/braincell/file_formats/asc.html), [NeuroML2](https://brainx.chaobrain.com/braincell/file_formats/neuroml2.html), [NeuroMorpho](https://brainx.chaobrain.com/braincell/file_formats/neuromorpho.html), [checkpointing](https://brainx.chaobrain.com/braincell/file_formats/checkpointing.html), and [morphology concept](https://brainx.chaobrain.com/braincell/concepts/morphology.html) |
| `skills/package-skills/braincell/references/multicompartment/probe-reference.md` | Named voltage, mechanism and current recordings, sampling schedules, result schemas, and legacy probes | [BrainCell 0.2.0 recording API](https://github.com/chaobrain/braincell/blob/v0.2.0/docs/design/network/current/recording.md) |
| `skills/package-skills/braincell/references/multicompartment/topology-building-and-visualization.md` | NodeTree, CV/branch/node views, placement verification, and visualization | [Visualization tutorial](https://brainx.chaobrain.com/braincell/tutorials/vis.html) and [filter tutorial](https://brainx.chaobrain.com/braincell/tutorials/filter.html) |

#### Script References

- `references/scripts/hh_neuron_basics.py`; [source](https://brainx.chaobrain.com/braincell/examples/hh_neuron_basics.html); canonical point-neuron current clamp; skill-body support.
- `references/scripts/fitting_hh_neuron.py`; [source](https://github.com/chaobrain/braincell/blob/main/examples/single_compartment/SC01_fitting_a_hh_neuron.py); complete custom HH derivative-free fitting composition; mirrored by `brainx-modeling-loop/references/parameter-fitting-workflow/scripts/fitting_hh_neuron.py`; requires the upstream input and output trace CSVs.
- `references/scripts/fi_curve.py`; [source](https://brainx.chaobrain.com/braincell/examples/fi_curve.html); vectorized current sweep; direct reference.
- `references/scripts/channel_ablation.py`; [source](https://brainx.chaobrain.com/braincell/examples/channel_ablation.html); current suppression comparison; channel-library branch.
- `references/scripts/calcium_channel_gating.py`; [source](https://brainx.chaobrain.com/braincell/examples/calcium_channel_gating.html); gating diagnostic; channel-library branch.
- `references/scripts/spike_frequency_adaptation.py`; [source](https://brainx.chaobrain.com/braincell/examples/spike_frequency_adaptation.html); calibrated dynamic calcium/KCa/AHP teaching model with a quiet baseline, strength sweep, and zero-conductance comparison; `mixions-for-adaptation.md`.
- `references/scripts/t_current_rebound.py`; [source](https://brainx.chaobrain.com/braincell/examples/t_current_rebound.html); post-inhibitory rebound; `mixions-for-adaptation.md`.
- `references/scripts/thalamic_neurons.py`; [source](https://brainx.chaobrain.com/braincell/examples/thalamic_neurons.html); advanced phenotype comparison; `mixions-for-adaptation.md`.
- `references/scripts/cell_multicompartment_reference.py`; [source](https://brainx.chaobrain.com/braincell/tutorials/cell.html); morphology-to-simulation workflow.

#### Boundaries and Common Failures

- `size=N` interpreted as compartments instead of independent cells.
- A `vmap` wrapper added to construct condition axes that `SingleCompartment(size=condition_shape)` already owns.
- Density and total quantities mixed.
- Bare physical values passed to BrainCell.
- Channel installed on the wrong ion/root.
- Leak placed inside an ion container.
- `MixIons` order inconsistent with `root_type`.
- Custom channel authored before checking built-ins.
- Multicompartment leaf opened before the workflow reference.
- `paint` and `place` semantics reversed.
- CV policy, locset, recording name, or topology selected blindly.
- Point-neuron networks routed to detailed Cell mechanisms, or spatial synapses reduced to point-neuron projections.

---

### brainevent

#### Purpose

- Boundary: represent binary events and route them through dense, explicit sparse, generated, or fixed-degree connectivity.
- Activate for `BinaryArray`, CSR/CSC decisions, JIT connectivity, fixed fan-in/out, event plasticity, or custom event operators.
- Primary path: classify event data → choose connectivity representation → construct → multiply → optionally update stored weights → transform → validate shape/orientation.
- Advanced branches: sparse formats, connectivity variants, plasticity, custom operators.

#### Essential Concepts
- BrainEvent provides data structures and algorithms for event-driven computation on CPUs, GPUs, and TPUs. By processing only the active (non-zero) spikes in a network, it models brain dynamics far more efficiently than dense matrix operations — while integrating seamlessly with JAX’s autodiff, JIT, and vmap
- The brain computes with spikes — sparse, binary events. Wrap a spike vector in BinaryArray, and any matrix multiplication against it skips the zeros and processes only the neurons that fired.
#### dense arrays and any of brainevent’s sparse connectivity structures that A BinaryArray multiplies against
- `BinaryArray` and `spikes @ connectivity`.
- `JITCScalarR` and seed stability.
- `FixedNumPerPre` versus `FixedNumPerPost`, with deprecated
  `FixedPostNumConn` / `FixedPreNumConn` alias recognition.
- Event-driven plasticity see synaptic-plasticity-modeling.md
- Custom CPU/GPU operator boundary.
#### Connectivity Decision Table we will include

| Format | Use when | Avoid when |
|---|---|---|
| Dense JAX/NumPy array | The matrix is small or genuinely dense (roughly more than 25% nonzero), or you need arbitrary per-entry weights with the simplest possible code. | The matrix is large and sparse, because storing and computing zeros wastes memory and compute. |
| CSR / CSC | You have an explicit, fixed sparse matrix and want fast row-oriented (CSR) or column-oriented (CSC) event-driven products. | Connectivity is generated randomly and the full matrix would not fit in memory. |
| JITC (`JITCScalarR`, `JITCNormalR`, `JITCUniformR`, …) | Connectivity is random with a fixed probability and should be regenerated on demand from a seed instead of materialized. | You need to inspect, mutate, or learn individual weights. |
| Fixed fan-in/out (`FixedNumPerPost`, `FixedNumPerPre`) | Each neuron has a fixed number of connections and you want that structure encoded directly. | Connection counts vary per neuron, or you need an explicit weight matrix. |

#### Canonical Workflow Scripts Included in the Skill

1. `BinaryArray`
2. Dense Connectivity
3. Explicit Sparse Connectivity: `CSR`
4. Generated Random Connectivity: `JITCScalarR`
5. Fixed Fan-Out Connectivity: `FixedNumPerPre`
6. Event-Driven Synaptic Plasticity
7. JAX Transform Pattern

API tables enumerate the complete decision-relevant variations: `CSR`, `CSC`,
all six scalar/normal/uniform JITC row/column classes, both
current fixed-degree directions, and their deprecated aliases. Each canonical
code example constructs only one representative connectivity API; variant
mechanics and coordinate-input conversion remain in references.

#### Reference Routing

```text
brainevent/
├── sparse-formats.md
├── JIT-connectivity-variants.md
├── Fixed-Connection-extension.md
├── synaptic-plasticity-modeling.md
├── custom-operators-cpu.md
└── custom-operators-gpu.md
```

All five required Markdown references are skill-local and already exist. Use BrainSpike for complete point-neuron network examples.

| Canonical reference | Need | Crafting source |
|---|---|---|
| `skills/package-skills/brainevent/references/sparse-formats.md` | CSR/CSC storage, conversion, and selection; reference-only coordinate edge-list import with `coo2csr()`; and the official two-layer sparse spiking-network practice | [Sparse matrices tutorial](https://brainx.chaobrain.com/brainevent/tutorials/data-structures/02_sparse_matrices.html), [sparse-data API](https://brainx.chaobrain.com/brainevent/reference/apis/sparsedata.html), [utilities API](https://brainx.chaobrain.com/brainevent/reference/apis/utilities.html) |
| `skills/package-skills/brainevent/references/connectivity-variants.md` | JITC distributions/orientations, current and deprecated fixed fan-in/out APIs, format choice, and the official large JITC and cortical fixed-degree applications | [JIT connectivity](https://brainx.chaobrain.com/brainevent/tutorials/data-structures/03_jit_connectivity.html), [fixed connections](https://brainx.chaobrain.com/brainevent/tutorials/data-structures/04_fixed_connections.html), [format guide](https://brainx.chaobrain.com/brainevent/how-to/data-structures/choosing-a-sparse-format.html), [sparse-data API](https://brainx.chaobrain.com/brainevent/reference/apis/sparsedata.html), [utilities API](https://brainx.chaobrain.com/brainevent/reference/apis/utilities.html) |
| `skills/package-skills/brainevent/references/synaptic-plasticity.md` | Pre/post event updates, CSR/dense routing, STDP overlay, and the official adaptive self-learning network | [Plasticity tutorial](https://brainx.chaobrain.com/brainevent/tutorials/events/synaptic-plasticity.html), [plasticity how-to](https://brainx.chaobrain.com/brainevent/how-to/data-structures/synaptic-plasticity.html), [operations API](https://brainx.chaobrain.com/brainevent/reference/apis/operations.html) |
| `skills/package-skills/brainevent/references/custom-operators-cpu.md` | Select and implement Numba CPU or raw C++ operators; define CPU registration and transformation rules; use the CPU argument ABI, compiler, cache, diagnostics, and verification workflows | [installation](https://brainx.chaobrain.com/brainevent/getting-started/installation.html), [Numba CPU](https://brainx.chaobrain.com/brainevent/tutorials/custom-operators/01_numba.html), [C++](https://brainx.chaobrain.com/brainevent/tutorials/custom-operators/04_cpp.html), [operator API](https://brainx.chaobrain.com/brainevent/reference/apis/operator.html), [`arg_spec`](https://brainx.chaobrain.com/brainevent/reference/kernels/arg-spec.html), [C++ API](https://brainx.chaobrain.com/brainevent/reference/kernels/cpp-api.html), [caching](https://brainx.chaobrain.com/brainevent/reference/kernels/caching.html) |
| `skills/package-skills/brainevent/references/custom-operators-gpu.md` | Select and implement Numba CUDA, Warp, raw CUDA, Pallas, Triton, or multi-backend GPU operators; define stream and GPU ABI rules; use compiler controls, cache, diagnostics, and verification workflows | [installation](https://brainx.chaobrain.com/brainevent/getting-started/installation.html), [Numba CUDA](https://brainx.chaobrain.com/brainevent/tutorials/custom-operators/02_numba_cuda.html), [Warp](https://brainx.chaobrain.com/brainevent/tutorials/custom-operators/03_warp.html), [CUDA](https://brainx.chaobrain.com/brainevent/tutorials/custom-operators/05_cuda.html), [operator API](https://brainx.chaobrain.com/brainevent/reference/apis/operator.html), [`arg_spec`](https://brainx.chaobrain.com/brainevent/reference/kernels/arg-spec.html), [C++ API](https://brainx.chaobrain.com/brainevent/reference/kernels/cpp-api.html), [compiler options](https://brainx.chaobrain.com/brainevent/reference/kernels/compiler-options.html), [caching](https://brainx.chaobrain.com/brainevent/reference/kernels/caching.html) |

#### Boundaries and Common Failures

- Continuous analog values wrapped as binary events.
- Large random matrices materialized unnecessarily.
- JIT connectivity used where per-edge weights must be learned.
- Coordinate edge-list input mistaken for a public BrainEvent matrix class.
- Fixed fan-in and fan-out reversed.
- Orientation inferred from class suffix without checking contraction.
- BrainEvent treated as a complete simulator.
- BrainMass coupling routed here without an explicit binary-event boundary.

---

### brainmass

#### Purpose

- Boundary: differentiable neural-mass modeling of aggregate population activity at the local-circuit, brain-region, multi-region, and whole-brain scales.
- Activate when aggregate population dynamics are explicitly represented. Activate alone for mass-model studies or with BrainSpike and/or BrainCell when aggregate dynamics participate in a multiscale model.
- Primary path: discover model → construct `*Step` → configure State/noise/units → simulate → observe → validate or fit.
- Advanced branches: model catalog, noise, coupling/delays, observations, fitting backends, datasets, analysis, task training, sweeps.

#### Essential Concepts

- BrainMass implements neural mass models with BrainState for differentiable, JAX-based whole-brain modeling.
- A `*Step` model defines regional dynamics; use `list_models()` for discovery and model selection.
- `Simulator` is the canonical runner: use callable or time-major `inputs`, named/callable/dict monitors, transient removal, post-update sampling, State initialization, and JIT controls before writing custom execution.
- Assess runner compatibility separately from catalog model scale: a compatible custom continuous-rate Module retains individual unit identity and equations; reject Simulator only for a concrete contract limitation.
- `in_size` is each realization's region or decision-unit shape; `Simulator.run(batch_size=...)` adds independent State realizations and returns `(time, batch, in_size...)` trajectories.
- For `WongWangStep`, choose thresholded `get_decision()` with an undecided state or explicit final `S1 - S2` dominance according to the scientific decision rule; do not treat them as equivalent.
- `Network` couples regional nodes, forward models map hidden activity to BOLD/EEG/MEG signals, and `Fitter` tunes trainable parameters to data.
- Attach stochastic noise to the model and seed every reported stochastic run.
- Configure a `Network` with connectivity, distance, transmission speed, coupling, and delays only after establishing the simulation environment and global `dt`.
- Prefer gradient-based fitting when the workflow is differentiable; route to gradient-free fitting only when the objective or model requires it.
- Preserve BrainUnit quantities throughout simulation, coupling, observation, and fitting boundaries.
- Route reusable initialization, encoding, metrics, optimization, surrogate-gradient, and cognitive-task details to the matching Braintools references.

#### Simulation and Training Rules

- Use BrainState random APIs such as `rand`, `randn`, and `randint` for stochastic initialization, with explicit seed control when results are reported.
- Use `braintools.init` for reusable State and parameter initialization policies, including newly sampled dimensionless initial arrays. Preserve supplied/frozen arrays and explicit per-observer RNG schedules.
- Use Braintools encoders only when experimental or task inputs must be converted into spikes.
- Use `brainmass.Simulator` for standard initialization, environment, transformed time loops, driven inputs, monitoring, and sampling.
- Use `brainstate.environ.context()` with `brainstate.transform.for_loop` or `scan` only when `Simulator` cannot express required State effects, explicit carry, checkpointing, or a stable benchmark compilation boundary.

#### Canonical Workflow Scripts Included in the Skill

1. Canonical Setup
2. Model Discovery
3. One Model Simulation
4. Noise + Random Seed Basics
5. Batching / Transform Basics
6. Small Network
7. Forward Models
8. Fitting With Gradients

#### Reference Routing

```text
brainmass/
├── modellibrary.md
├── simulator-input-monitor-api.md
├── noiseprocesses.md
├── coupling-network-api.md
├── forward-observation-api.md
├── fitting-with-objectives-api.md
├── datasets-api.md
├── visualization-analysis-api.md
├── batch-transform-acceleration.md
├── horn-task-training.md
├── brainstate/
│   ├── parameter-constraints-regularization.md
│   └── parameter-transforms-regularizers-catalog.md
├── braintools/
│   ├── cogtask.md
│   ├── data-preprocessing.md
│   ├── metric.md
│   ├── optimizer.md
│   ├── parameter-initializer.md
│   └── surrogate.md
└── parameter-sweeps-and-regime-analysis.md
```

The skill defines eleven BrainMass references, two local BrainState parameter references, and six local Braintools training references.

Route them through four workflow categories:

| Category | References |
|---|---|
| Modeling, simulation, and analysis | `modellibrary.md`, `simulator-input-monitor-api.md`, `noiseprocesses.md`, `datasets-api.md`, `coupling-network-api.md`, `forward-observation-api.md`, `visualization-analysis-api.md` |
| Fitting and regime exploration | `fitting-with-objectives-api.md`, `parameter-sweeps-and-regime-analysis.md` |
| HORN task training | `horn-task-training.md`, `braintools/cogtask.md` |
| Shared data, execution, and optimization support | `braintools/data-preprocessing.md`, `batch-transform-acceleration.md`, both `brainstate/` references, `braintools/metric.md`, `braintools/optimizer.md`, `braintools/parameter-initializer.md`, and `braintools/surrogate.md` |

| Canonical reference | Need | Crafting source |
|---|---|---|
| `skills/package-skills/brainmass/references/modellibrary.md` | Model inventory, categories, state variables, use cases, `list_models()`, `ModelInfo`, and Wong-Wang decision semantics | [Models API](https://brainx.chaobrain.com/brainmass/reference/models.html), [utilities API](https://brainx.chaobrain.com/brainmass/reference/utilities.html) |
| `skills/package-skills/brainmass/references/simulator-input-monitor-api.md` | Standard runner inputs, monitor forms, sampling, initialization/JIT controls, and model-versus-trial axes | [Orchestration API](https://brainx.chaobrain.com/brainmass/reference/orchestration.html), [generated Simulator API](https://brainx.chaobrain.com/brainmass/reference/generated/brainmass.Simulator.html) |
| `skills/package-skills/brainmass/references/noiseprocesses.md` | Noise-family inventory, seeding, stochastic runs, and batched ensembles | [Noise API](https://brainx.chaobrain.com/brainmass/reference/noise.html), [noise tutorial](https://brainx.chaobrain.com/brainmass/tutorials/03_noise.html) |
| `skills/package-skills/brainmass/references/coupling-network-api.md` | Coupling mechanisms, delays, and network variants | [Coupling API](https://brainx.chaobrain.com/brainmass/reference/coupling.html), [network tutorial](https://brainx.chaobrain.com/brainmass/tutorials/04_building_a_network.html), [coupling/delays concept](https://brainx.chaobrain.com/brainmass/concepts/coupling_and_delays.html) |
| `skills/package-skills/brainmass/references/forward-observation-api.md` | HRFBold, kernels, TemporalAverage, BOLDSignal, EEG/MEG, and lead fields | [Forward API](https://brainx.chaobrain.com/brainmass/reference/forward.html), [observation API](https://brainx.chaobrain.com/brainmass/reference/observation.html), [forward-model tutorial](https://brainx.chaobrain.com/brainmass/tutorials/05_forward_models.html) |
| `skills/package-skills/brainmass/references/fitting-with-objectives-api.md` | Simulator, Network, Fitter/FitResult, objective functions, and backend boundaries | [Orchestration API](https://brainx.chaobrain.com/brainmass/reference/orchestration.html), [gradient fitting](https://brainx.chaobrain.com/brainmass/tutorials/06_fitting_with_gradients.html), [gradient-free fitting](https://brainx.chaobrain.com/brainmass/tutorials/07_gradient_free_fitting.html), [custom objective](https://brainx.chaobrain.com/brainmass/howto/custom_objective.html) |
| `skills/package-skills/brainmass/references/datasets-api.md` | Dataset registration/loading, Connectome, Signal, and task containers | [Datasets API](https://brainx.chaobrain.com/brainmass/reference/datasets.html) |
| `skills/package-skills/brainmass/references/visualization-analysis-api.md` | Plotting, aligned two-signal Pearson diagnostics with validity/axis checks, FC/FCD, and spectral analysis | [Visualization API](https://brainx.chaobrain.com/brainmass/reference/viz.html), [analysis how-to](https://brainx.chaobrain.com/brainmass/howto/analyze_results.html), [Pearson matrix API](https://brainx.chaobrain.com/braintools/apis/generated/braintools.analysis.population.functional_connectivity.html) |
| `skills/package-skills/brainmass/references/batch-transform-acceleration.md` | JIT, transformed loops, `scan`, `vmap`, checkpointing, batched initial conditions, and sweeps | [BrainMass batch and accelerate](https://brainx.chaobrain.com/brainmass/howto/batch_and_accelerate.html), with [BrainTrace release notes on per-sample vmap](https://brainx.chaobrain.com/braintrace/changelog.html) only for the vmap-per-sample comparison already used by the skill |
| `skills/package-skills/brainmass/references/horn-task-training.md` | HORN components, task datasets, direct optimizer loops, and held-out metrics | [HORN API](https://brainx.chaobrain.com/brainmass/reference/horn.html), [task-training tutorial](https://brainx.chaobrain.com/brainmass/tutorials/08_training_on_tasks.html), [HORN case study](https://brainx.chaobrain.com/brainmass/gallery/case_studies/horn_cognitive_task.html) |
| `skills/package-skills/brainmass/references/parameter-sweeps-and-regime-analysis.md` | Regime exploration and sensitivity analysis distinct from fitting | [Parameter-sweeps how-to](https://brainx.chaobrain.com/brainmass/howto/parameter_sweeps.html) |
| `skills/package-skills/brainmass/references/brainstate/parameter-constraints-regularization.md` | Constrained or regularized fitted and directly trained parameters | BrainState parameter-model, constraint, regularization, and generated API sources mirrored by the owning BrainState reference |
| `skills/package-skills/brainmass/references/brainstate/parameter-transforms-regularizers-catalog.md` | Exact transform and regularizer selection after the parent parameter workflow | BrainState transform and regularization APIs and implementations mirrored by the owning BrainState reference |
| `skills/package-skills/brainmass/references/braintools/cogtask.md` | Phase-structured cognitive trials for direct HORN training | [Cognitive-task API](https://brainx.chaobrain.com/braintools/apis/cogtask.html) |
| `skills/package-skills/brainmass/references/braintools/data-preprocessing.md` | Optional encoding of experimental or task inputs before custom training | [Encoder API](https://brainx.chaobrain.com/braintools/apis/braintools.html) |
| `skills/package-skills/brainmass/references/braintools/metric.md` | HORN losses and held-out metrics or fitting statistics outside `brainmass.objectives` | [Loss API](https://brainx.chaobrain.com/braintools/apis/metric.html), [analysis API](https://brainx.chaobrain.com/braintools/apis/analysis.html) |
| `skills/package-skills/brainmass/references/braintools/optimizer.md` | Optimizers, learning-rate schedules, standalone search wrappers, and update lifecycle | [Optimization API](https://brainx.chaobrain.com/braintools/apis/optim.html), [optimization tutorials](https://brainx.chaobrain.com/braintools/optim/index.html) |
| `skills/package-skills/brainmass/references/braintools/parameter-initializer.md` | Model, fitting, HORN, bounded initial-array replay and distance-modulated parameter initialization | [Initializer API](https://brainx.chaobrain.com/braintools/apis/init.html) |
| `skills/package-skills/brainmass/references/braintools/surrogate.md` | Custom hard-threshold or spiking training paths; not canonical HORN or `Fitter` | [Surrogate-gradient API](https://brainx.chaobrain.com/braintools/apis/surrogate.html) |

#### Script References

- `references/scripts/gradient-free-fitting.py`; [source](https://brainx.chaobrain.com/brainmass/tutorials/07_gradient_free_fitting.html); Nevergrad and derivative-free SciPy; fitting parent.
- `references/scripts/resting-state-meg-whole-brain-pipeline.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/case_studies/resting_state_meg.html); network → MEG → FC; coupling → forward-observation.
- `references/scripts/eeg-fitting-with-gradients.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/case_studies/eeg_fitting.html); gradient fitting and EEG recovery; fitting parent.
- `references/scripts/seizure-epileptor-case-study.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/case_studies/seizure_epileptor.html); disease dynamics; model library.
- `references/scripts/wong-wang-decision-making.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/case_studies/decision_making.html); stochastic decision trials; model library.
- `references/scripts/horn-cognitive-task-training.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/case_studies/horn_cognitive_task.html); task training; HORN branch.
- `references/scripts/hopf-bifurcation-single-node.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/hopf.html); minimal oscillator; model library.
- `references/scripts/wilson-cowan-ei-dynamics.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/wilson_cowan.html); E/I population rates; model library.
- `references/scripts/jansen-rit-eeg-proxy.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/jansen_rit.html); EEG proxy; model library → forward-observation.
- `references/scripts/kuramoto-synchronization.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/kuramoto.html); coupled oscillators; model library.
- `references/scripts/wong-wang-dmf-resting-state.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/wong_wang_exc_inh.html); dynamic mean field; model library.
- `references/scripts/linear-baseline-node.py`; [source](https://brainx.chaobrain.com/brainmass/gallery/model_zoo/linear.html); analytical sanity check; optional model-library script.

#### Boundaries and Common Failures

- BrainMass treated as a full general-purpose framework.
- Noise passed to `Simulator.run()` instead of the model.
- Delay-coupled `Network` built before global `dt`.
- Batched output axis misunderstood.
- Wrong monitor path for network node State.
- Raw oscillatory traces fitted with unsuitable pointwise loss.
- Gradient-free fitting chosen by default.
- BOLDSignal used when fast differentiable HRF convolution is intended.
- Units dropped at observation boundaries.
- Task training expanded into the canonical body.

---

### brainspike

Use BrainSpike as the sole point-neuron skill, including routing for simulation, custom models, training, and multiscale point-neuron components. Keep the Simulator path in the root and route native custom dynamics, BPTT/pp-prop, and common-clock coupling to their verified references. Use `references/migration-boundary.md` for remaining Simulator, alignment, and multirate limits.

Own model selection, synapses/connectivity, devices, spatial construction, parity, numerical categories, and seven network examples under `references/nest-compatible/`. Own perturbation validity under `references/perturbation-experiment-validity.md`. Use `references/spatial-connectivity.md` as the focused entry for native spatial masks, distance-unit boundaries, explicit geometric edge imports and independent topology parity; retain the API catalog in the NEST-compatible reference.

Keep BrainSpike-specific initializer, encoding, surrogate, metric, optimizer, current, and topology guidance local. Keep unit-aware array creation in BrainUnit and generic State, control flow, and delay buffers in BrainState. Remove retired BrainPy-dependent examples and legacy skill references from the workspace; recover original sources from Git history when needed. Do not publish or route to an archive copy.


### braintrace

#### Purpose and boundary

- Boundary: relieve BPTT sequence-memory pressure and enable memory-efficient temporal training for recurrent and spiking networks with BrainTrace models, algorithms, compilation, and BrainState-owned temporal gradient accumulation.
- Treat online learning through eligibility traces as the mechanism for memory efficiency, not the primary routing goal.
- Canonical path: compose prebuilt `braintrace.nn` layers → choose a built-in algorithm → compile and inspect → reset model and eligibility State → train → validate.
- Escalate from prebuilt layers to built-in ETP operations, then to a custom ETP primitive, only as required.
- Route general State, Module, transformation, and optimizer lifecycle to BrainState; route neuron and synapse dynamics to BrainSpike or BrainCell; route offline BPTT without eligibility traces away from BrainTrace.

#### Underlying mental model

- BPTT retains or rematerializes a sequence trajectory whose memory grows with sequence length; BrainTrace carries compressed gradient history forward in eligibility State instead.
- Prebuilt `braintrace.nn` layers package ETP primitives, the low-level mechanism for temporal credit assignment.
- Hidden State carries information between steps; `braintrace.compile()` discovers its parameter relationships and records them in `ETraceGraph`.
- A BrainTrace algorithm updates eligibility State during the forward sequence and exposes gradients without retaining the full unrolled graph.

#### Three-level construction path

| Level | Decision |
|---|---|
| 1. Prebuilt layers | Default to `braintrace.nn` layers and a built-in algorithm. |
| 2. Built-in ETP operations | Build a custom layer or model only when prebuilt layers are insufficient. |
| 3. Custom ETP primitive | Define a primitive only when built-in ETP operations cannot express the computation. |

Keep level 1 complete in the root skill. Explain ETP only enough to predict compilation and gradients; route level 2 and 3 implementation to references.

#### Canonical workflow included in the root skill

1. Compose prebuilt `braintrace.nn` recurrent and readout layers.
2. Compile once with built-in `D_RTRL` and a representative step.
3. Inspect `learner.report` and `learner.show_graph()` before training.
4. Register parameters and an optimizer; reset both model and eligibility State at sequence boundaries.
5. Accumulate online gradients with `etrace_grad`, calling the learner once per step loss. Update parameters once per sequence. Use `etrace_evolve` for evaluation.
6. Verify loss, parameter changes, State shapes, and graph reuse.

Keep this workflow inline. The current `skills/package-skills/braintrace/` draft has no `scripts/` directory, so do not restore the obsolete external-example inventory from the previous plan.

Target BrainTrace `0.2.8` in BrainX `2026.10.25`. Check the [tagged release](https://github.com/chaobrain/braintrace/tree/v0.2.8) for exact APIs and use the [BrainTrace quickstart](https://brainx.chaobrain.com/braintrace/quickstart/quickstart.html) for the sequence-driver pattern.

#### Reference routing

Route model construction through prebuilt layers, built-in ETP operations, and custom primitives in that order.

| Canonical reference | Open when | Scope | Crafting sources |
|---|---|---|---|
| `skills/package-skills/braintrace/references/pre-built-braintrace-layer.md` | Selecting or composing the default model | BrainTrace layer families and BrainState-owned supporting layers | [layers API](https://brainx.chaobrain.com/braintrace/apis/nn.html), [layers tutorial](https://brainx.chaobrain.com/braintrace/tutorials/neural_network_layers.html) |
| `skills/package-skills/braintrace/references/ETP operators.md` | Prebuilt layers cannot express a required custom layer or model | Built-in ETP operations, dispatch, units, transforms, and trace participation | [concepts API](https://brainx.chaobrain.com/braintrace/apis/concepts.html), [operators tutorial](https://brainx.chaobrain.com/braintrace/tutorials/five_primitive_functions.html) |
| `skills/package-skills/braintrace/references/Drtrl.md` | Using or validating canonical D-RTRL | Recurrence, sequence gradients, resets, memory, and BPTT boundary | [D-RTRL tutorial](https://brainx.chaobrain.com/braintrace/tutorials/drtrl.html), [algorithms API](https://brainx.chaobrain.com/braintrace/apis/algorithms.html) |
| `skills/package-skills/braintrace/references/pp_pprop workflow.md` | D-RTRL trace memory is unsuitable or an SNN needs factorized traces | `pp_prop`, SNN integration, masked sequence training, and memory validation | [pp-prop tutorial](https://brainx.chaobrain.com/braintrace/tutorials/pp_prop.html), [SNN online learning](https://brainx.chaobrain.com/braintrace/tutorials/snn_online_learning.html) |
| `skills/package-skills/braintrace/references/algorithm selection.md` | Choosing beyond D-RTRL | Public estimators, guarantees, and constructor options | [Algorithms API](https://brainx.chaobrain.com/braintrace/apis/algorithms.html) |
| `skills/package-skills/braintrace/references/batching.md` | Adding batch axes or multi-step wrappers | Mapping ownership, batched compilation, mapped resets, and data wrappers | [Batching strategies](https://brainx.chaobrain.com/braintrace/advanced/batching.html) |
| `skills/package-skills/braintrace/references/custom ETP primitives.md` | Built-in ETP operations cannot express the computation | Primitive registration, ETP rules, compiler integration, and validation | [custom ETP primitives](https://brainx.chaobrain.com/braintrace/advanced/etp_primitives.html) |
| `skills/package-skills/braintrace/references/customizing_primitive_transforms.md` | Reparameterizing a weight or adding transform hooks | Trace attachment, chain-rule placement, units, and fast-path gating | [parameter transforms](https://brainx.chaobrain.com/braintrace/advanced/customizing_primitive_transforms.html) |
| `skills/package-skills/braintrace/references/custom algorithms.md` | Built-in algorithms cannot express the research method | Algorithm bases, trace lifecycle, solve hooks, and inspection | [custom algorithms](https://brainx.chaobrain.com/braintrace/advanced/custom_algorithms.html), [algorithms API](https://brainx.chaobrain.com/braintrace/apis/algorithms.html) |
| `skills/package-skills/braintrace/references/compiler_internal.md` | Root-level graph inspection cannot diagnose custom behavior | Discovery, graph execution, control-flow policy, and low-level diagnostics | [compiler internals](https://brainx.chaobrain.com/braintrace/advanced/compiler_internals.html), [compiler API](https://brainx.chaobrain.com/braintrace/apis/compiler.html) |

Open `compiler_internal.md` only after `learner.report` and `learner.graph` cannot explain custom behavior.

#### Boundaries and common failures

- The prebuilt → built-in ETP → custom primitive order is skipped.
- Primitive or algorithm internals displace the prebuilt workflow in the root skill.
- A valid exclusion is treated as a failure without reading its report reason.
- The compiler runs inside the training loop or receives an example input with the wrong batch/feature shape.
- Mapping is applied twice or bypassed through a mapped learner's `.module`.
- Only recurrent State or only eligibility State is reset between independent sequences.
- The step loss calls the learner more than once or updates the optimizer before sequence gradient accumulation completes.
- D-RTRL or pp-prop is claimed to equal BPTT outside the estimator's documented mathematical regime and without a reduced-oracle check.
- New code uses the historical `ES_D_RTRL` name instead of `pp_prop`.
- Activation, normalization, or pooling layers are imported through deprecated `braintrace.nn` forwarding instead of their owning package.
- Unsupported hidden-State control flow is used without following compiler policy or redesigning the step.

---

### brainx-acceleration

#### Purpose

- Boundary: diagnose and plan/refactor performance improvements in BrainX/BrainState simulations.
- Activate for speed, GPU use, vectorization, batching, sweeps, memory, many trials, compile/runtime separation, throughput, or multi-device scaling.
- Primary path: hot-path inventory → pattern classification → prioritization → one-axis rewrite → semantic validation → warm benchmark.
- Advanced branches: exact control flow, JIT, vmap, grad, RNG, checkpointing, multi-device work.

#### Essential Concepts

- Optimization priority: correctness → State/RNG safety → shape stability → warm runtime → memory → device scale.
- Population arrays and transformed time loops.
- Batched and mapped State.
- Parameter gradients versus per-sample gradients.
- Stable JIT boundary.
- Single-device cleanup before multi-device work.

#### Canonical Workflow Scripts Included in the Skill

1. Inventory shapes, State, loops, transforms, RNG, host interaction, and connectivity.
2. Classify inefficiencies using the skill's pattern vocabulary.
3. Rank impact, semantic risk, and confidence.
4. Build a tiny deterministic baseline.
5. Rewrite one axis at a time.
6. Compare outputs, final State, RNG, gradients, shapes, warm runtime, and memory.
7. Report findings, proposed patch, validation, and residual risk.

Canonical compositions: `jit(scan(step))`, `jit(vmap(run_trial))`, batched-State time scans, mapped ensembles, compiled `grad(loss_over_batch)`, and checkpointed long sequences.

#### Reference routing

Keep diagnosis, the canonical rewrite sequence, and parity gates in the acceleration root. Put the detailed audit checklist and axis-specific patterns in `skills/brainx-acceleration/references/audit-and-rewrite-patterns.md`. Keep exact transform and randomness semantics in their owning BrainState references.

| Route | Open when |
|---|---|
| `brainstate` → `SKILL.md` | Before a nontrivial State-aware rewrite. |
| `brainstate` → `references/brainstate/transformation-jit-expansion.md` | JIT boundaries, static arguments, recompilation, or benchmarking. |
| `brainstate` → `references/brainstate/transformation-vmap-expansion.md` | Batch, trial, ensemble, State-axis, or RNG mapping. |
| `brainstate` → `references/brainstate/transformation-grad-expansion.md` | Parameter gradients or finite-difference replacement. |
| `brainstate` → `references/brainstate/brainstate-control-flow-patterns.md` | Time loops, transformed branches, or checkpointing. |
| `brainstate` → `references/brainstate/randomness-and-reproducibility.md` | Independent random streams, key restoration, or replay. |

---

### brainx-visualization

#### Purpose and boundary

- Boundary: create and review diagnostic or final scientific figures from an already selected BrainX route and its run artifacts.
- Preserve the biological meaning, axes, units, observation mapping, conditions, and provenance established by the active package route.
- Canonical path: state the figure question -> bind source evidence -> validate the data contract -> choose the highest-level visualization API -> render -> compare with raw values -> export and record provenance.
- Visualization communicates evidence; it does not compute acceptance, repair an invalid model or observation mapping, or substitute appearance for scientific validation.

#### Underlying mental model

- A figure maps selected BrainX evidence through declared transformations to visual encodings that answer one scientific question.
- The active BrainX route defines the meaning of every State, event, compartment, region, quantity, and observation; array shape does not define that meaning.
- A figure contract binds mode, source runs, variables, axes, units, transformations, aggregation, uncertainty, controls, destination, and output settings.
- `diagnostic` figures may use unaccepted runs when labeled; `final` figures use accepted run IDs unless failed or null evidence is intentionally shown and labeled.
- Classify work separately as `audit`, `adapt`, or `create`: audits preserve originals, adaptations preserve scientific meaning while fitting the layout to real data, and creation writes scripts and outputs in the research project rather than the installed skill.

#### General visualization layer

Prefer the selected package visualization API, then `braintools.visualize`, then high-level `matplotlib.pyplot` composition. Keep the root skill's representative BrainTools routes limited to decisions that affect the canonical path:

Classify each figure by scientific or manuscript role rather than file extension: pair validation overlays with residuals when useful, uncertainty summaries with raw samples and declared `n`, phase or regime views with their sampling rule, time-frequency views with the recorded interval and colorbar quantity, and training or fitting summaries with held-out and residual evidence.

| Data or question | Representative route |
|---|---|
| Time-major traces | `line_plot(...)` or `population_activity(...)` |
| Flat spike events | `spike_raster(...)` |
| Dense `(time, neuron)` spikes | `raster_plot(...)` |
| Connectivity or other matrices | `connectivity_matrix(...)` or the matching statistical heatmap |
| Low-dimensional dynamics | `neural_trajectory(...)` or `phase_portrait(...)` |
| Stimulus-response behavior | `tuning_curve(...)` |
| Distributional evidence | `distribution_plot(...)` and the matching statistical helper |
| Training or fitting diagnostics | `learning_curve(...)` or `residual_plot(...)` |
| Hover, zoom, or dashboard exploration | Interactive BrainTools APIs returning Plotly figures |
| Spatial depth or time evolution | BrainTools 3D or animation APIs only when depth or evolution is part of the question |

The root canonical example composes a spike raster and population activity with one `plt.subplots(...)` call, passes `ax=` to each BrainTools helper, labels units, exports once, and closes the figure.

Keep concrete general BrainTools families in three progressive-disclosure references:

| Route | Open when | Scope |
|---|---|---|
| `skills/brainx-visualization/references/neural-data-visualization.md` | Selecting neural event, activity, connectivity, dynamical, topology, tuning, spatial, or general 3D figures. | Event-list versus dense-raster contracts, time-major activity, source-to-target matrices, trajectories, phase portraits, tuning, topology, 3D selection, and comparison integrity. |
| `skills/brainx-visualization/references/statistical-and-model-visualization.md` | Inspecting assumptions or distributions, comparing groups, diagnosing regression, or evaluating classification and learning behavior. | Raw-data and uncertainty rules, statistical helpers, residual diagnostics, ROC-versus-precision-recall decisions, learning curves, and model-comparison integrity. |
| `skills/brainx-visualization/references/interactive-and-visualization-styling.md` | Adding Plotly exploration, dashboards, themes, palettes, colormaps, export, or animation. | Plotly return behavior, stable interactive encodings, scoped styles, color semantics, output selection, animation contracts, and performance boundaries. |

The root selects among these families and contains one static neural composition. It does not duplicate their API tables, variant workflows, export mechanics, or animation details.

#### Figure integrity and publication output

- Freeze displayed cases, thresholds, smoothing, aggregation, exclusions, normalization, axis limits, and color limits before inspecting intervention outcomes.
- Preserve raw per-condition evidence beside aggregates and declare sample size and uncertainty.
- Follow the destination specification first; otherwise use intentional single- or double-column physical dimensions, vector output for line art, and sufficient raster resolution.
- Use explicit units, one readable font system, consistent panel labels and comparison styles, accessible palettes, unclipped layout, and legends or grids that remain secondary to data.
- Adapt a reference figure by scientific role and real data geometry rather than cloning its layout; reduce markers and overplotting before enlarging dense figures, and use an inset only for a scientifically important local detail in unused space.
- Render and inspect every export for blank output, clipping, overlap, misleading scale, overplotting, and disagreement with source values.
- Record work type, scientific role, question, mode, source run IDs and hashes, acceptance status, variables and units, transformations, uncertainty, controls, plotting source, output settings, and verification in `FIGURE_MANIFEST.md`.
- Explain each figure beside it in the research report, covering what it shows, the supported conclusion, and relevant limitations; adapt technical detail to the researcher's prompt. Use the accompanying response for standalone visualization.

#### Second-layer routes

| Route | Open when | Scope |
|---|---|---|
| `skills/package-skills/braincell/references/multicompartment/topology-building-and-visualization.md` | BrainCell morphology branches, CVs, runtime nodes, selector placement, topology, or mechanism values must be visualized. | Branch/CV/node selection, initialization, physical versus topological views, selector coverage, and value coloring. |
| `skills/package-skills/brainmass/references/visualization-analysis-api.md` | BrainMass trajectories, phase portraits, connectivity, FC/FCD, or spectra must be computed or plotted. | `brainmass.viz`, BrainTools metrics, time-major and sampling rules, unit boundaries, analysis workflows, and failures. |

Do not duplicate these package-specific workflows inside `skills/brainx-visualization/`.

#### Boundaries and common failures

- The figure is designed before its question, mode, evidence, and destination are fixed.
- Biological meaning, time axis, region order, or units are guessed from shape.
- Dense spike matrices and flat event arrays are sent to the wrong raster API.
- Integration `dt` is used after recording subsampling changed the plotted interval.
- Package-owned morphology or BrainMass analysis is rebuilt with generic plotting code.
- Comparison scales, smoothing, normalization, or exclusions vary without disclosure.
- A reference figure is cloned without adapting its layout to the scientific role and real data geometry.
- Existing figures are overwritten, or plotting scripts and outputs are written into the installed skill directory.
- Diagnostic output is presented as final evidence, or a visual pattern is treated as scientific acceptance.
- Final artifacts are delivered without source provenance and render inspection.

---

### brainx-general-guard

#### Purpose and boundary

- Open first for every BrainX modeling, simulation, training, review, debugging, or optimization task.
- When the request is an end-to-end project (new or changed model, mechanism comparison, simulation or fitting study, experiment-derived prediction, or scientific result report), open `brainx-modeling-loop` immediately after this guard and complete its step-0 clarification gate before opening package-specific skills. Use this guard alone for focused package or API work whose model design is already fixed.
- Identify every modeling scale explicitly represented, then open only the package skills that own those scales. Keep the guard active as the cross-cutting implementation layer.
- Follow: classify represented scales → check only whether required packages are present → study the owning package skills and task-relevant example scripts → reconcile examples with the current root workflow → choose owning-package orchestration → compose absolutely simple code → transform only custom stateful execution → validate scientific behavior.

#### Modeling-scale routing

| The task explicitly represents | Open |
|---|---|
| NEST-compatible point-neuron network simulation | BrainSpike |
| Native point-neuron composition, training, or multiscale coupling | BrainSpike |
| Ions, channels, compartments, or cellular morphology | BrainCell |
| Aggregate neural populations, local circuits, brain regions, or whole-brain dynamics | BrainMass |
| Detailed cells connected through spatially placed synapses | BrainCell |
| Detailed cells coupled to point neurons | BrainCell + BrainSpike |
| Point-neuron spiking networks coupled to aggregate regional dynamics | BrainSpike + BrainMass |
| Cellular mechanisms coupled to aggregate neural-mass dynamics | BrainCell + BrainMass |
| Cellular biophysics, point-neuron networks, and aggregate population dynamics interacting in one workflow | BrainCell + BrainSpike + BrainMass |

Use the finest explicitly modeled unit to distinguish adjacent scales: point-neuron tasks select BrainSpike and its migration boundary, explicit cellular mechanisms select BrainCell, and aggregate population variables select BrainMass.

Keep the implementation at the selected scale. Do not introduce aggregate population-rate State into a point-neuron model, or point neurons into an aggregate model, merely to simplify execution. When both mechanisms are scientifically represented, treat the task as multiscale and open both owning skills.

When represented scales exchange signals, open `brainx-modeling-loop` → `references/multiscale-coupling.md` for exchanged observables, units, axes, clocks, and causal order.

#### Installed-package inspection boundary

- Treat BrainX packages in the active virtual environment only as execution dependencies, never as modeling documentation.
- Check only whether each required package is present or importable, then stop inspecting the environment.
- Never query versions, distribution metadata, dependencies, installation history, installed files, modules, symbols, signatures, docstrings, runtime definitions, or object internals.
- Never open, search, or read installed source, type stubs, generated files, caches, or build metadata.
- If a package is present, move immediately to the selected modeling skills. If it is absent, report only its absence and route installation work to BrainX-install.

#### Required modeling-skill and script study

1. Read every selected modeling skill completely and identify its mental model, lifecycle, invariants, canonical workflow, decision boundaries, and common failures.
2. Follow its exact routing instructions and open every reference required by the user's task.
3. Open and study every referenced example script that is highly related to the task; reading only the root skill is incomplete.
4. Trace model construction, initialization, State and data flow, execution, transformations, outputs, and validation through each relevant script.
5. Reconcile each script with the current root skill; preserve its scientific pattern while replacing superseded low-level infrastructure with the owning package's current canonical API.
6. Derive the implementation from those reconciled patterns before adapting it to the user's scientific model.

#### Essential principles

1. Prioritize owning-package orchestration. Use the highest-level selected-package API that preserves the scientific operation, such as `brainmass.Simulator`, `Network`, `Fitter`, or `brainmass.viz`, before composing lower-level BrainState control flow.
2. Write BrainX-native code. Keep BrainX abstractions intact; use BrainUnit and BrainTools for operations they own, and isolate generic Python, NumPy, or JAX to documented dimensionless model inputs, host statistics, serialization, timing, device reporting, custom presentation, or verified API gaps.
3. Import package namespaces once. Use `import brainunit as u` for BrainUnit and the full package name for other BrainX packages, then keep API ownership visible through qualified names such as `brainstate.transform.for_loop` and `braintools.input.Constant`. Do not import functions or classes individually when the package namespace exposes them; import a documented submodule only when the owning package requires it.
4. Enforce absolute coding simplicity. Invest in studying the relevant examples and authoritative APIs, then deliver the smallest clear composition that preserves the scientific contract, correctness, required performance, focused verification, and requested output quality. Keep one-off demonstrations concrete; add configuration objects, result classes, helper layers, CLI options, or extra artifacts only for required variation or reuse, or when they reduce total complexity.
5. Transform custom stateful execution. Use `brainstate.transform` only when the owning package cannot express required inputs, monitors, State effects, or a stable compilation boundary; use `for_loop` when effects live in `State` and `scan` when an explicit carry must pass between steps. Compile one logical rollout; allow a small host loop across causally sequential trials when the boundary must reset selected State while preserving learned State.
6. Validate scientific claims. Derive claims from observables that distinguish the claimed mechanism, validate the baseline and mechanism before calibration, and label unsourced calibrated regimes phenomenological. Freeze parameters, evaluation seeds, metrics or scores, thresholds or windows, and displayed cases before viewing intervention outcomes, or calibrate separately and report held-out or nearby sensitivity. Validate each matched control independently, then compare and save paired control and intervention evidence at every nuisance setting and aligned physical time or event landmark; a normalized summary is not a substitute. At causal branches, verify and save every relevant State and protocol input, vary only the declared intervention, preserve per-condition evidence plus its aggregation, and keep causal wording at that level unless a mediator-specific manipulation and event-outcome concordance isolate the named event. Apply each claim's full predicate: require time-resolved source-to-route-to-target order for propagation and exact element order for sequence direction, and identify supplied drive or retained boundary State as external seeding. For categorical maps, retain every continuous boundary observable, plot and save the exact threshold reduction, require measured departure before sustained recovery, and never force a category. Claim an interval or region only when sampling resolves its extent across multiple points; otherwise report a sampled point or optimum and refine the sampling. Run independent controls and mechanism checks through the same mapped or batched path as the intervention.
7. Keep visualization simple without lowering figure quality. Use the simplest highest-level API that expresses the required scientific figure: prefer the selected BrainX package's visualization API, then BrainTools visualization APIs, then high-level `matplotlib.pyplot`. Write absolutely simple Matplotlib code: compose every figure with exactly one `plt.subplots(...)` call and only basic high-level plotting methods. Use `plt.figure`, `GridSpec`, `add_subplot`, projection-specific axes, custom artists, manual axes placement, style systems, or layout scaffolding only when the user explicitly requests a result that `subplots()` cannot express. Preserve intentional size, units, readable labels, title, comparison styles, legend, unclipped layout, and sufficient output resolution.

Before a generic library replaces a BrainTools-owned operation, require an API-gap artifact naming the checked BrainTools APIs, exact missing capability, smallest external boundary, and unit, State, shape, and numerical parity evidence. Missing one optional backend is not a general BrainTools gap when another routed API covers the operation.

8. Keep the guard's mechanism-comparison invariant brief: preserve distinctions required by the question and check assumptions that could change the conclusion. Route the detailed workflow to `skills/brainx-modeling-loop/references/mechanism-comparison.md`.

#### Reference routing

| Route | Open when |
|---|---|
| `skills/package-skills/brainunit/SKILL.md` | Physical quantities, units, or the canonical `brainunit.math` workflow |
| `skills/package-skills/brainunit/references/array-creation.md` | Specialized unit-aware constructors, ranges, grids, filled arrays, or matrix patterns |
| `skills/package-skills/brainunit/references/array-mechanics.md` | Indexing, functional updates, reshaping, broadcasting, joining, splitting, or named-axis transformations |
| `skills/package-skills/brainunit/references/math-function-library.md` | Mathematical-function selection by input and output unit semantics |
| `skills/package-skills/brainstate/SKILL.md` | State, Module, environment, initialization, randomness, or canonical transformations |
| `skills/package-skills/brainstate/references/brainstate/brainstate-control-flow-patterns.md` | Loop, carry, branch, or checkpointing selection |
| `skills/package-skills/brainstate/references/brainstate/transformation-jit-expansion.md` | JIT boundaries and compilation behavior |
| `skills/package-skills/brainstate/references/brainstate/transformation-grad-expansion.md` | Gradient targets, returns, or higher-order differentiation |
| `skills/package-skills/brainstate/references/brainstate/transformation-vmap-expansion.md` | Mapped or shared State axes, ensembles, or sweeps |
| [Official BrainTools API index](https://brainx.chaobrain.com/braintools/apis/braintools.html) | A BrainTools capability is not covered by an active package reference |

#### Boundaries and common failures

- Generic NumPy or JAX used as the starting architecture.
- BrainX functions or classes imported individually when the package namespace already exposes them.
- Lower-level BrainState execution that duplicates an owning package's runner, initialization, inputs, monitoring, or sampling.
- Manual math, array manipulation, or infrastructure that duplicates BrainUnit or BrainTools.
- Python loops around repeated State updates in a simulation rollout.
- Raw JAX transformations applied to State-aware code.
- Units or State effects lost at raw-array boundaries.
- Host-side statistics, serialization, timing, device reporting, or custom presentation forced into BrainX without an owning API.
- BrainX API names or signatures invented without checking documentation.

---

### brainx-install

#### Purpose

- Boundary: inspect, diagnose, plan, modify with approval, and verify a compatible BrainX environment.
- Before a BrainX task, gently check whether the BrainX meta-package is installed in the intended Python environment; activate this skill when it is absent.
- Also activate for installation, upgrade, downgrade, repair, version mismatch, Python compatibility, CPU/CUDA/TPU selection, or import failures.
- Primary path: inspect → collect versions → match release tuple → assess Python/hardware → propose exact changes → obtain approval → modify → verify → hand the original task back to the relevant BrainX package skill.

#### Essential Concepts

- BrainX release tuple.
- Subpackage versions need not numerically match.
- Meta-package extras: CPU, CUDA 12/13, TPU.
- Existing environment-manager preservation.
- Mandatory human approval for installation.
- Match the Python interpreter and JAX constraints to the selected release. BrainX 2026.10.25 requires Python 3.12 or newer. Historical releases retain their own Python floors.

#### Canonical Workflow Scripts Included in the Skill

1. Inspect project manifests, lockfiles, interpreter, and manager.
2. Collect installed BrainX/JAX versions.
3. Match an official BrainX release tuple.
4. Check Python compatibility.
5. Inspect intended backend and devices.
6. Classify the environment.
7. Present exact commands and package changes.
8. Obtain explicit approval.
9. Apply the minimal approved change.
10. Verify tuple, imports, dependencies, hardware, and project behavior.
11. After a passing installation, state that the section was for BrainX package installation and return to the user's original BrainX task.

Minimal inline scripts: read-only shell/Python inspection commands and post-install verification commands.

#### Reference Routing

```text
brainx-install/
├── compatibility-and-release-matching.md
```

- Compatibility matching is the first decision after inspection.
- Hardware selection should not open unless CPU/GPU/TPU choice is involved.
- Repair opens only after diagnosis and before an approved mutation.
- The current `SKILL.md` frontmatter is malformed: its closing delimiter is a long hyphen line instead of `---`.

Create a skill-local `skills/brainx-install/references/` directory.

| Canonical reference | Need | Crafting source |
|---|---|---|
| `skills/brainx-install/references/compatibility-and-release-matching.md` | Release tuples, exact/partial matching, release drift, historical/yanked releases, and compatibility evidence | [BrainX summary](https://brainx.chaobrain.com/summ/) plus the skill's compatibility-classification sections |

No nested Markdown layer is declared.

#### Script References

- No standalone scripts are bundled.
- Inline inspection/verification commands remain appropriate because environment managers differ.
- Release source: [BrainX releases](https://brainx.chaobrain.com/summ/).
- Backend source: [BrainX installation](https://brainx.chaobrain.com/summ/install.html).

#### Boundaries and Common Failures

- Latest subpackage versions installed independently.
- Environment manager guessed.
- CPU/CUDA/TPU silently selected.
- Mutation performed before approval.
- Working historical release upgraded unnecessarily.
- Import success treated as tuple compatibility.
- GPU visibility treated as consent.
- Lockfiles or manifests modified without approval.
- Broad eager dependency upgrade used.
- A passing installation treated as completion of the user's original modeling or coding task.
- Malformed frontmatter prevents reliable skill discovery.

---

### brainx-doc-sync

Keep this development skill under `.agents/skills/brainx-doc-sync/`. The
installer and evaluation snapshot use the separate distribution tree in
`skills/`. Set `metadata.internal` on the development skill so the Agent Skills
CLI skips it during default discovery.

Run the weekly GitHub Actions link audit against the skills in `manifest.json`.
Publish broken link candidates and unexpected redirects in the run summary and
retain the full JSON report with source locations. Keep the BrainPy-State index
under `source_html_references/` for historical migration.

Use this authoring skill to maintain BrainX documentation against a declared
release. Inventory maintained Markdown with the read-only link auditor, then
verify destination identity and version-specific claims against official
sources before editing. Validate affected runtime examples in the target
environment and sync shared BrainTools references from their authoring source.

Keep link status, claim support, and runtime evidence separate. Keep the root
workflow compact and route evidence handling and refinement handoff to its
local references. Run this skill outside the frozen evaluator; it does not
select a new release, upgrade an environment, or modify archived cases.

## Refinement evaluation

Current evaluations and nested reviews use the `magpie-local` provider:
container requests reach the host shim at `http://host.docker.internal:3426/v1`,
which forwards to Magpie on host port 3425 and translates the model listing
to the pinned Codex catalog schema. Keep both services running and inject
the proxy credential through `OPENAI_API_KEY`. Changing the provider or
endpoint starts a new baseline.

Use `brainx-display-cases/windows-docker/run-refinement-case.sh` as the single Docker harness
on macOS, Linux, and Windows Git Bash; retain Seatbelt only as historical reference.
Run Python from the evaluation image and freeze its image ID before launch.
Mount the current skill snapshot read-only at `/bundle/skills` and in the
isolated Codex home; mount the reviewer at `/bundle/mcp-servers` to preserve
its relative bundle layout. Expose only a dedicated output directory, not the
staging tree. Use one pinned CLI (0.166.0) for evaluation and review. Expose the existing
`codex`/`codex-reply` MCP tools through an adapter to the native App Server
stdio protocol; preserve thread IDs, continuation, read-only execution and
mandatory BrainX instructions. Do not depend on the removed `mcp-server`
command or install a legacy CLI.
Require a real reviewer handshake before evaluation. Preserve failed runs,
record the CLI version, reviewer transport and platform, and use only dummy credentials and a
local endpoint for authentication smoke tests. Start a new baseline after
changing provider, model, architecture, or historical isolation environment.
Freeze the launcher/helpers before execution and record their hashes. Use the
pinned nested-reviewer seccomp profile and verify actual read-only filesystem
access before paid execution; do not grant privileged mode or SYS_ADMIN.
Verify BrainX imports inside Bash login shells before paid execution. Preserve
original case prompts; approved scientific variants require a separate prompt,
an explicit byte count and SHA-256, and a descriptive non-checkpoint run name.
See `how-to-refine-skill.md` for setup and execution.

## Evaluation cases

Use the [maintained case documentation](docs/cases/) for experiment prompts
and results. Use the [refinement guide](how-to-refine-skill.md) to reproduce
the evaluation workflow.

## Braintools References

Use `braintools-references/` as the authoring source for shared Braintools
knowledge. Sync only the API facts and examples each consumer needs into its
`references/braintools/` tree. Keep installed skills self-contained and keep
the full shared release and migration notes in the authoring source.

| Canonical reference | Consumers | Need | Crafting sources |
|---|---|---|---|
| `braintools-references/braintools-cogtask.md` | BrainMass | Build and generate cognitive-task trials for task-training workflows | [Cognitive-task API](https://brainx.chaobrain.com/braintools/apis/cogtask.html) |
| `braintools-references/braintools-connectivity.md` | BrainSpike | Select point-neuron or compartment-aware topology and produce aligned edge lists, weights, delays, and metadata | [Connectivity API](https://brainx.chaobrain.com/braintools/apis/conn.html) |
| `braintools-references/braintools-data-preprocessing.md` | BrainMass, BrainSpike | Convert experimental or task inputs with latency, rate, Poisson, population, Bernoulli, delta, step-current, spike-count, temporal, or rank-order encoders and related spike operations | [Encoder API](https://brainx.chaobrain.com/braintools/apis/braintools.html) |
| `braintools-references/braintools-input-current.md` | BrainCell, BrainSpike | Generate and compose unit-aware stimulation currents, pulses, waveforms, and stochastic processes, then pass time-major current arrays into transformed rollouts | [Input-current API](https://brainx.chaobrain.com/braintools/apis/input.html), [BrainState `for_loop`](https://brainx.chaobrain.com/brainstate/apis/generated/brainstate.transform.for_loop.html) |
| `braintools-references/braintools-parameter-initializer.md` | BrainMass, BrainSpike | Select and compose reusable state, parameter, weight, and distance-modulated connectivity initializers | [Initializer API](https://brainx.chaobrain.com/braintools/apis/init.html) |
| `braintools-references/braintools-metric.md` | BrainCell, BrainMass, BrainSpike, BrainTrace | Select losses and evaluation metrics for fitting, task training, simulation analysis, and online learning, including classification, regression, ranking, spike-train, synchronization, LFP, and connectivity metrics | [Loss API](https://brainx.chaobrain.com/braintools/apis/metric.html), [analysis API](https://brainx.chaobrain.com/braintools/apis/analysis.html) |
| `braintools-references/braintools-optimizer.md` | BrainCell, BrainMass, BrainSpike, BrainTrace | Select optimizers, learning-rate schedules, Optax bridges, and SciPy or Nevergrad wrappers for training, fitting, and online parameter updates | [Optimization API](https://brainx.chaobrain.com/braintools/apis/optim.html), [optimization tutorials](https://brainx.chaobrain.com/braintools/optim/index.html) |
| `braintools-references/braintools-surrogate.md` | BrainMass, BrainSpike | Select functional or object-style surrogate gradients and tune their shape parameters for differentiable workflows containing non-differentiable spike functions | [Surrogate-gradient API](https://brainx.chaobrain.com/braintools/apis/surrogate.html) |
