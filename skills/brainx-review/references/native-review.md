# Native read-only BrainX review

Choose the native `brainx-reviewer` for evidence review in Claude Code or Codex. Use the BrainX review command for a frozen scientific review that requires a durable receipt, restart and deduplication. The command starts the Claude Code role directly or delegates once to the installed native Codex role in a private review work directory. The reviewer has no project writes, file tools, network-search tools or MCP tools.

## Freeze and submit

Identify the reviewed Run or Comparison, locked claim and project-relative evidence paths. Include the specification, study notes, implementation, tests, execution provenance, deterministic assessment and relevant original artifacts. Include applicable fitting or training evidence, contrary observations, limitations and the prior objections addressed by this version. Preserve binary and oversized artifacts under their recorded references with verified text summaries when sufficient.

Prepare a JSON specification with `provider` (`claude` or `codex`), the concrete `model`, stable `reviewId`, `prompt` and `coverage` (`none`, `training`, `fitting` or `training+fitting`). Give `files` as the exact project-relative UTF-8 paths and `required` as the corresponding path groups `specification`, `study`, `implementation`, `tests`, `run`, `assessment`, and `coverage` when applicable. Use forward slashes. Preserve the generated request verbatim.

```bash
npx brainx-skill review packet request.json > frozen-review.json
npx brainx-skill review run frozen-review.json > review-receipt.json
```

The Claude Code route uses the installed `claude` executable with configured API credentials. The Codex route uses the installed `codex` executable and its existing login. Missing or mismatched evidence blocks dispatch. The model receives the exact packet as reference data and must return a report citing its digest. A reserved request remains bound to its original identity. Replay the same request and `reviewId` to read its saved receipt.

## Continue and inspect

For an explicit continuation, write a JSON file containing the existing `reviewId`, a stable `followupId` and the follow-up `prompt`. Preserve the receipt and its original report separately.

```bash
npx brainx-skill review reply followup.json > followup-receipt.json
npx brainx-skill review history archived-review.json
```

Record the actual provider, native reviewer thread, packet and policy digests, report digest and verdict. Apply PASS only to the frozen scope. Preserve REFUSE or BLOCKED reasons and link any new proposal to the revised subject. The history command reads previously saved receipts, including earlier MCP receipts, without opening a model session.
