# Read-only Codex evidence review

Use this workflow for a frozen modeling result when Codex is the configured reviewer. The reviewer service injects one authoritative `system-prompt.md` contract. Preserve the service's returned Markdown as the exact report.

## Prepare the request

Identify the reviewed Run or Comparison, locked scope and exact artifact paths. Include the specification, study notes, implementation, test evidence, execution provenance and raw artifacts, deterministic assessment and claim-evidence links. Include applicable training or fitting evidence, prior objections that the current subject addresses, unfavorable observations and explicit limitations. Keep binary and oversized evidence at its recorded path and include a verified text summary and digest manifest when sufficient.

The calling host prepares an authorized path packet using `node evidence.mjs PROJECT_ROOT REVIEW_REQUEST.json --packet` from the installed Codex reviewer runtime. List the project-relative UTF-8 files in the request's `files` field. Retain the exact packet bytes and record its digest with the Subject reference.

Use `mcp__codex__review-run` with `reviewId`, `prompt`, `coverage`, `required`, and `evidence`. Choose a stable project-specific ID and preserve it with the frozen subject. Use `none`, `training`, `fitting` or `training+fitting` for coverage. Group the exact required paths under `specification`, `study`, `implementation`, `tests`, `run` and `assessment`, with `coverage` paths for active fitting or training. Name the scoped claim in `prompt`. Include the project `cwd` and approved path-based request when a legacy read-only fallback is available.

With a complete valid packet the service uses native Codex CLI under read-only permissions with shell, other MCP tools and web search disabled. The service uses the retained legacy Codex route when declared evidence is missing before dispatch. Integrity errors and uncertain started reviews stay blocked. Use the exact same request with the same ID to retrieve a saved receipt. Do not allocate a replacement ID to retry an uncertain submission.

## Preserve and continue the review

Record the returned `threadId`, route, evidence digest, result and exact Markdown report. Use `mcp__codex__review-reply` with the saved `reviewId` and a stable `followupId` for an explicit read-only continuation. The service retains the original thread across process restarts. Existing `step5-review`, `step5-reply`, `codex` and `codex-reply` remain usable for the earlier interfaces and their saved histories. For an earlier direct Codex MCP receipt with no routed review ID, use the original `codex-reply` thread when needed.

Apply PASS to the frozen scope. Preserve REFUSE findings and link the next proposal to the revised subject and original receipt. Preserve BLOCKED reasons with the evidence gaps or uncertain submission. A new decision should follow the actual findings and current evidence.
