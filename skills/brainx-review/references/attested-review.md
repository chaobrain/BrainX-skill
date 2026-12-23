# Attested review of the CPU reference

Use this workflow for the linear voltage decay reference. One qualification check serves CLI and Studio. Studio imports its output through the existing Markdown path. A provider response supplies review evidence. An operator-managed trust policy establishes whether the named actor may attest the evidence as an independent reviewer.

## Trust and scope

Choose `--trust` from an operator-managed directory outside the research workspace. Keep the trust policy and the private keys inaccessible to the workspace writer. The policy contains `version: 1`, `environment: fixture | deployment`, and an `actors` object with `authority`, `backend` and `reviewer` entries. Each entry contains a distinct `principal` and OpenSSH `public_key` in key-type and base64 form, without the comment. The operator must establish distinct control of reviewer and author identities and read-only access for the reviewer before selecting deployment trust.

Use OpenSSH `ssh-keygen -Y sign` with namespace `brainx-research-v1` and the actor's established key. Store the detached `.json.sig` beside the exact signed JSON. The checker uses `ssh-keygen -Y verify` against only the corresponding public key from the selected trust policy. Signatures authenticate the actor's statement about scope, read access and execution. Confirm those facts at their source before signing.

Use the [deployment handoff](p3-deployment-handoff.md) and [operator trust template](trust.template.json) to prepare the exact unsigned packets and collect the role-specific signatures. For automated deployment acceptance, append `--require-qualified` to `check`.

## Run and review

1. Run `python formal.py WORKSPACE prepare AUTHOR` from the Research script location or pass the absolute script path. Record the emitted RunSpec and its protocol reference. The authority signs the frozen scope and independent reviewer appointment.
2. Give the reviewer the RunSpec, protocol and reference objective. Arrange actual read-only access. Save the raw received response and record its SHA-256. Append a review using the Research Tree API and have the actual reviewer sign the frozen review reference. A refusal returns to the responsible author for a correction and a new frozen subject and review. A blocked review leaves formal eligibility unresolved.
3. Run `python formal.py WORKSPACE run SPEC PRE_REVIEW --trust TRUST` only after the exact pre-review has passed. Preserve the returned conclusion and its linked Assessment and Run. Have the backend authority attest the actual Run, timestamps, pre-review and terminal state.
4. Give the reviewer the frozen Assessment, original observation and applicable policy. Append and sign the post-review for that exact Assessment. A scientifically valid negative result can receive review PASS.
5. Run `python formal.py WORKSPACE check CONCLUSION PRE_REVIEW POST_REVIEW --trust TRUST`. Add `--markdown` to the check for Studio import.

## Files under receipts/

| File | Signed payload fields in addition to `version: 1` |
|---|---|
| `authorization-<spec-ref>.json` | `protocol_ref`, `spec_ref`, `author`, `reviewer`, `authorized: true`, `independent_reviewer: true`, `expires_at` in ISO 8601 with timezone |
| `review-<review-ref>.json` | `review_ref` |
| `backend-<run-ref>.json` | `run_ref`, `spec_ref`, `pre_review_ref`, `terminal`, `started_at`, `finished_at` |
| `native-<sha256>.json` | Original reviewer response bytes, referenced from the immutable review record |

Use the `review` Tree kind, attaching `protocol` and `subject` refs. The subject is the exact RunSpec for `phase: pre`, or the exact Assessment for `phase: post`. Record `reviewer`, `verdict`, `access: read-only`, `decided_at` with timezone, `findings`, and `native_receipt_sha256`. Set `evidence_refs` to the RunSpec alone for pre-review and to the Assessment followed by its Run for post-review. Each revision gets its own receipt filenames. Preserve earlier reviews and refusals.

## Interpret the result

An intact fixture chain produces `FIXTURE_VERIFIED`. `QUALIFIED` requires deployment trust, current signed authorization, both scoped review decisions, an attested terminal Run, and conclusive recomputation. Absent, unreadable or mismatched evidence yields `UNVERIFIED` and a concrete reason. The numeric comparison, research criterion and review outcomes are separate fields. The formal schema describes the output shape. Re-run the checker with the exact evidence and trusted policy to establish its provenance.
