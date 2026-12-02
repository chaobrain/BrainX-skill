# Controlled skill snapshot comparison

The current cohort is complete. See `RESULT.md` and
`evaluation-exclusive-coordinated-disk/comparison-results.json` for the mixed
outcome: local native-compliance gain in 07, evidence/delivery regression in 07,
and no acceptance gain in 08. No generated artifacts were repaired.
The user will manually restart other chats; do not send coordination messages.

Completed cohort: `evaluation-exclusive-coordinated-disk/`, prepared from the
same frozen `evaluation-http-ready/` inputs after the user supplied a two-hour
idle window. Keep all previous failed attempts; never overwrite their folders.
`evaluation-exclusive-window-1249/` is invalidated: another short-lived Studio
container appeared during its first generator. The user chose to continue
using local Docker; the exclusion policy remains unchanged.
The resumed attempt was also invalidated by a new delegation-budget container.
The user explicitly authorized coordination with three active chats to defer
new Docker launches. `coordination.json` records that scope and the required
release notification. Existing jobs are allowed to finish safely before the
coordinated cohort launches; no peer containers are terminated.
The first coordinated controller was stopped while waiting, before any model
call, to move temporary workspaces from C: to the more spacious D: drive.
Both arms use that same temporary root. This is a storage preparation change,
not a discarded scientific outcome or another skill-refinement checkpoint.

Compare the existing eight-file native-API refinement under one new Windows/
Docker execution baseline. Both arms receive BrainX skills. `before-skills`
comes from the frozen `parallel-three-20261201` bundle; `after-skills` comes
from the distribution tree frozen at preparation time; later workspace edits
are outside this treatment. Do not change either snapshot after freeze.

Run 07 before/after, then 08 after/before. Run one generator at a time with
four CPUs, 8 GiB memory, the same pinned image, CLI, provider, model, xhigh,
recording helper and 1800-second budget. Keep the original prompt bytes as the
complete stdin user message. Freeze the common procedural and scientific
contract for each case before either arm. Neither generator sees the other
snapshot, earlier outputs, reviewer findings or this comparison plan. Start
both independent reviews only after all four generators have exited.

Use a task-owned transport on port 3436 forwarding to the existing provider on
3425. Preserve its source and catalog hashes; leave the other evaluation
transport on port 3426 unchanged. Refuse to launch while other known evaluation
generators are active. Freeze and inspect actual container resource limits,
commands and read-only snapshot mounts without archiving credential-bearing
environment variables.

`evaluation-http-ready/` completed all four generations and both reviews, but
its host logs reveal other evaluations restarted during generation. Preserve
it as shared-host evidence; do not claim host isolation from its matching
per-container controls. `evaluation-exclusive-host/` was stopped and archived
after 40 seconds of its first generator: an unrelated project's acceptance
container exposed a hole in a name-prefix-only guard. Its after arm never ran.

`evaluation-exclusive-docker/` stopped before any generator: its overly broad
filter classified its own unnamed preflight container as external. Preserve
that failure. `evaluation-exclusive-named/` is a failed preparation, not an
evaluation: a controller variable collision prevented creation of study.json.
The regression is covered by the preparation test.

`evaluation-exclusive-attributed/` replays the same frozen inputs with exclusion
covering every visible Docker container except exact owned names. The harness
now explicitly names preflight and archive containers, as well as generators;
ownership is assigned before creation, never inferred from a name prefix. It waits
for 30 seconds without other containers before each phase, then samples once
per second. If another container starts, it stops only its own exact named
containers and preserves an invalidated attempt. This bounds observed Docker
overlap; it cannot certify non-container host or remote load. Independently
audit its samples with `audit-host-exclusion.py`; driver success alone is not
an exclusion audit or a scientific verdict.

This attributed attempt has now been stopped and archived: another project's
`brainx-studio-*` container started during its first generator. The guard
worked; no isolated comparison completed. See `RESULT.md` for the remaining
exclusive-window requirement. Do not reexecute this interrupted directory.

`evaluation/` preserves an
execution-preflight connection refusal before any generator launched; a prior
standalone preflight had passed. Replace the launcher's fixed one-second delay
with an actual HTTP/model-catalog readiness check, and reuse the exact frozen
before/after skill bytes for the new study. `study/` and `controlled-study/` are
superseded preparation snapshots: neither launched a generator. The final
preflight checks CLI/imports/catalog, real reviewer handshake, enforced
read-only sandbox and exact Docker stdin bytes without a model call.

```powershell
python brainx-display-cases/controlled-snapshot-comparison-20261202/audit-comparison.py brainx-display-cases/controlled-snapshot-comparison-20261202/evaluation-http-ready
python brainx-display-cases/controlled-snapshot-comparison-20261202/test-exclusive.py -v
```

For another replay, use `named-exclusive-replay.py prepare --source <frozen-cohort>
--output <new-directory>`, then `execute --output <new-directory>
--credential-env-file <local-secret-file>`. Never execute over an existing
attempt. The prepared copy pins the controller and all input bytes; changing
those bytes makes execution fail before model calls.

The existing defects in 07/08 define the questions: spatial topology ownership,
bounded initialization and aligned Pearson diagnostics. Assess applicable
responsibilities only; a diagnostic that the scientific workflow does not need
is not required merely to exercise an API. Recalculate scientific metrics,
inspect State/units and audit recording coverage independently of native use.
Report regressions and missing evidence even when native API use improves.

Treat generated model choices as outcomes of the generation process. They do
not by themselves invalidate the matched execution controls. Different models,
workloads or estimands do prevent direct comparison of their scientific effect
sizes and simulation runtimes; judge artifact quality against the same frozen
acceptance instead.

This is an evaluation of an already-authored patch, not another numbered
refinement checkpoint and not a continuation of legacy macOS runs. Do not
repair generated code or relabel historical verdicts. One generation per
snapshot per case can establish an observed case-specific contrast under
matched controls. It does not establish a general effect, statistical
significance or a simulation speedup; generation randomness and upstream model
identity beyond the exposed model ID remain limitations. If no improvement is
observed, report that result rather than changing the acceptance criteria.
