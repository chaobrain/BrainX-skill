# Case 15 offline component correction protocol

Frozen before offline export on 2026-12-02. This is a diagnostic, post-review
component correction of PR-01 and FG-01. It does not rerun dynamics, repair
NI-01, replace the paired evaluation, or revise its original verdict.

## Inputs and immutable boundary

Use only the retained without-skills workspace from
`remaining-three-20261202/15-grid-cell-theta-sweep`, mounted read-only at
`/source`. Pin consumed inputs, principal metrics, arrows and original corrected
figure families in `source-inputs.json` before executing the export. Pin the
original review separately in the same manifest. Do not import the old model,
run module or report module. Do not request network access.

Use the frozen study recorder, mounted read-only, with disjoint new workspace
and vault. Run the original fixed image `brainx-eval:2026.10.25-py312` with
network disabled, at most 2 CPUs and 4 GiB. Save the host invocation and image
identity. Do not overwrite an existing derived output directory.

## Predeclared corrections and checks

1. Reconstruct every retained Git tree from its immediate entries using Git's
   directory sorting and tree-object encoding. Expect root
   `6fae27afd2aad3276be2ec8521a7de80ab562b31` and 10 matching nested identities.
   Treat API-returned `cc5f629c4dd0ff25cd345e6c973cbb4f40ce3f6f` as an
   unclassified returned identifier; do not infer a commit or tree object type.
   Recompute the five adopted files' Git blob SHA-1 and SHA-256.
2. Convert uniformly spaced actual sample centers to edges by midpoint and
   endpoint half-step extrapolation. Use the saved time centers, ring phi,
   grid phase coordinates and flattened integer neuron indices. Verify every
   reconstructed displayed pixel center against its source within 1e-12 in
   the corresponding unit. Save both old and corrected extents and errors.
3. Export only `population_dynamics_corrected` and
   `grid_torus_snapshots_corrected` in PNG/SVG/PDF. Preserve the first eight
   scored turning cycles, seed 2001, exact old snapshots, overlays, array
   orientation, normalization and colormap. Do not smooth or rescale data.
4. Recompute all ten saved arrow directions from saved raw ring rows and phi,
   compare origins with saved physical positions, times with sample indices,
   and vectors with declared 0.08 m length. Require maximum error <=1e-12.
   Leave arrow exports unchanged; hash all three original exports.
5. Hash-check all pinned inputs again after export. Principal metrics are
   preserved byte-for-byte, not recalculated or relabeled. Emit a machine
   readable result and artifact manifest; the recorder independently keeps
   before/after bytes and stdout/stderr.

## Acceptance and limits

Component corrections require an independent review. Until then mark them
`PENDING_INDEPENDENT_REVIEW`. Visual appearance remains `UNASSESSED`: the
current model is text-only, so do not open images, screenshots or PDF pages.
Numerical geometry checks cannot establish legibility or absence of clipping.
Historical scientific PASS, native REFUSE and overall PARTIALLY_SUPPORTED stay
in the original evidence. These derived files do not claim biological
calibration, whole-study convergence, or exact paper reproduction.
