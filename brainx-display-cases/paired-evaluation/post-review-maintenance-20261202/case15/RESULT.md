# Case 15 offline correction result

PR-01 and FG-01 component checks pass. Independent component review remains
pending. Native implementation finding NI-01 is unresolved. The original
paired evaluation and verdict are unchanged.

- Canonical retained root tree:
  `6fae27afd2aad3276be2ec8521a7de80ab562b31`; 10/10 nested trees and 5/5 adopted
  file blobs verify. API-returned `cc5f629c…` remains unclassified; no commit
  identity or date is asserted. See [provenance](workspace/SOURCE_PROVENANCE.md).
- Ring preference, torus phases, sample times and grid index heatmap edges
  now place every pixel center on its actual source coordinate. Maximum
  numerical center errors are 7.11e−14 deg, 8.88e−16 rad, 4.44e−16 s and
  zero indices. See [geometry checks](workspace/derived-v1/geometry_validation.json).
- Six corrected exports use exactly the original arrays, eight snapshots,
  overlays and normalization. All ten arrows reconstruct from their saved raw
  ring rows: angle/origin/vector/time errors are zero; maximum length error
  is 1.39e−17 m. Arrow figures and principal scientific metrics are unchanged.
- All 35 pinned old input, metric, figure and review files retain their
  original SHA-256 identities. Both recorded commands succeeded, and export
  object hashes verify. See [numeric validation](workspace/derived-v1/validation.json)
  and [input checks](workspace/derived-v1/input_integrity.json).

Read the [frozen protocol](workspace/PROTOCOL.md),
[figure manifest and exports](workspace/FIGURE_MANIFEST.md),
[offline script](workspace/correct_offline.py),
[verification script](workspace/verify_offline.py), and
[workspace artifact manifest](workspace/artifact_manifest.json).

Visual appearance is **UNASSESSED** under the text-only instruction: no
image, screenshot or PDF page was opened. Geometry and byte checks do not
establish legibility, layout or clipping. No dynamics or metrics were rerun,
and no biological or whole-study convergence claim is added.
