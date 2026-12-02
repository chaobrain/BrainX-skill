BrainX Skill 1.0.18 records 3 commits merged into `main`.

## Release record

- **Version:** `1.0.18`
- **Previous release:** `v1.0.17`
- **Commits included:** 3

## Fixes

### fix: install dependencies before recovering npm releases ([`c8e29b8`](https://github.com/chaobrain/BrainX-skill/commit/c8e29b889600beebf98e499f0cdc532ba0c72022))

No additional commit description was provided.

**Changed files:** `.github/scripts/release-workflow.test.mjs`, `.github/workflows/release-notes.yml`

### fix(ci): delete documentation artifact after deployment (#17) ([`bf3fb55`](https://github.com/chaobrain/BrainX-skill/commit/bf3fb5534c52d29d639e07b5d9a2bbdc10fd7161))

No additional commit description was provided.

**Changed files:** `.github/workflows/deploy-docs.yml`

## Other changes

### Refine BrainX skill guidance and native API checks (#19) ([`97d0a1e`](https://github.com/chaobrain/BrainX-skill/commit/97d0a1e1e3e5c0d0ef2a14287a338bc4ea170314))

Align specification authorization with the modeling scope, refine BrainMass and BrainSpike API guidance, and cover constant Pearson inputs with pinned-runtime regression tests.

**Changed files:** `.github/scripts/test_native_api_boundaries.py`, `.github/scripts/test_point_neuron_routing.py`, `.github/workflows/agent-skills-validation.yml`, `BrainX doc style.md`, `braintools-references/braintools-input-current.md`, `braintools-references/braintools-metric.md`, `braintools-references/braintools-parameter-initializer.md`, `brainx-closed-loop-plan.md`, `plan.md`, `skills/brainx-modeling-loop/SKILL.md`, `skills/package-skills/brainmass/SKILL.md`, `skills/package-skills/brainmass/references/braintools/metric.md`, and 6 more

**Full Changelog:** https://github.com/chaobrain/BrainX-skill/compare/v1.0.17...v1.0.18
