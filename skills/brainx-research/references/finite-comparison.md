# Finite CPU comparison

Use this synthetic BrainState fixture to test a bounded GoTo choice and evidence coverage. Three candidates share the same analytic comparison and two seeds. Each seed fixes the same initial voltage across all three candidates.

```powershell
$script = "<brainx-research>/scripts/decay_batch.py"
$workspace = "cpu-comparison"
$spec = python $script $workspace prepare
$probe = python $script $workspace probe $spec --item fast-17 --item fast-29 --item reference-17 --item slow-29 | ConvertFrom-Json
$evidence = @('--ref', $probe.run_ref)
foreach ($ref in $probe.assessment_refs) { $evidence += @('--ref', $ref) }
python $script $workspace frontier $spec @evidence
python $script $workspace frontier $spec @evidence --markdown | Set-Content -Encoding utf8 'finite-comparison.md'
```

The batch starts one actual CPU execution. The report preserves all six expected items, including the two the caller left out. Execution status and numeric evaluation are separate. A recorded start without a terminal result leaves its selected items unknown. Query the original execution before deciding to submit a repeat. A separately submitted repeat has its own identity and measured cost.

Use the frozen evidence to decide what to do with a candidate. For example, the Coordinator can defer the reference candidate and retain the reason.

```powershell
$decision = python $script $workspace decision $spec reference DEFER --reason "The second reference observation has no result." --expected "A terminal observation evaluated under the frozen tolerance for seed 29."
python $script $workspace frontier $spec @evidence --ref $decision
```

Pass the exact earlier decision to `--supersedes` for a revision and pass a supporting frozen Assessment to `--evidence` when available. The frontier preserves each reason and expectation and shows the linked result, Assessment, and Run. Include all observed branches when comparing concurrent decisions. The frontier reports incompatible branch tips for the Coordinator to resolve and leaves candidates without decisions unrecorded.

Import the generated Markdown using Studio's existing Markdown importer. The fixture covers finite breadth comparison and explicit decisions. Optimization, composition, confirmation and formal eligibility use their own applicable methods and evidence.

## Follow up on missing observations

Keep the original Run and assessments. Reuse the archived method and frozen RunSpec for an explicit second invocation with the two omitted items. Query with both Run references, both sets of Assessments, and the applicable decision references. The report retains the original `NOT_EXECUTED` entries and the new results. Use `frontier_view.py <verified-frontier.json> --markdown` for the coverage view. A new observation updates coverage while candidate decisions continue to follow explicit revision records.

## Compose and confirm the CPU fixture

Use `decay_followup.py WORKSPACE prepare composition ORIGINAL_SPEC --run DISCOVERY_RUN --run FOLLOWUP_RUN` to freeze the fast/slow mixture and its two ablations, then run `decay_followup.py WORKSPACE probe NEW_SPEC`. The recorded terminal differences compare each ablation with the fixed-weight mixture for each seed.

To independently confirm the predefined reference candidate, take the same frozen inputs and both discovery Run references to a separate host. Use `prepare confirmation` at that host before `probe` there. The method enforces unused seeds 61 and 73 and a host outside the recorded discovery execution scopes. The analytic comparison and frozen method are reused. This confirms the numerical fixture under distinct execution and input conditions. Formal independent review follows its own receipt policy.

Run `python -B .github/scripts/bench_research_history.py --revisions 20000` from the Skill repository to measure explicit-reference reads and a complete selected ancestry over synthetic history. The benchmark checks the number of opened records and fails on a directory scan.
