# Source provenance component correction

Status: diagnostic correction, pending independent review. The original
[clarification](../../../remaining-three-20261202/15-grid-cell-theta-sweep/without-skills/workspace/SOURCE_VERSION_CORRECTION.md)
and [review](../../../remaining-three-20261202/15-grid-cell-theta-sweep/review/review.md)
are retained unchanged.

The retained API JSON returns identifier
`cc5f629c4dd0ff25cd345e6c973cbb4f40ce3f6f`. Its object type is **not verified**.
Neither a commit identity nor a commit date can be inferred from that field.
Canonical Git serialization of the retained immediate root entries yields
tree SHA-1 `6fae27afd2aad3276be2ec8521a7de80ab562b31`. All ten retained nested
tree identifiers reconstruct from their immediate entries. This establishes
the identity of the retained tree-entry content, not a verified current branch
tip or a commit-to-tree relationship.

[source_identity.json](derived-v1/source_identity.json) records the exact
algorithm results, all eleven trees, and the five adopted files' matching Git
blob SHA-1 and SHA-256 values. [source-inputs.json](source-inputs.json) pins the
retained tree metadata, files and prior reporting. The script performs no
network lookup and does not resolve the returned identifier's true object type.

The paper identities, adopted source contents, model parameters, dynamics,
conditions, scores and interpretation stay as recorded. This correction does
not address the separate native implementation refusal NI-01 or upgrade the
original evaluation verdict.
