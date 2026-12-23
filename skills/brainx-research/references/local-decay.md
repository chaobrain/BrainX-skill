# Reproduce the CPU reference check

Use Python with `brainstate`, `brainunit` and CPU-capable `jax`. The Windows baseline used Python 3.13, BrainState 0.6.0, BrainUnit 0.6.0 and JAX 0.12.0.1. Keep the installed Research and Evaluate skills as siblings.

```powershell
$script = "<brainx-research>/scripts/local_decay.py"
$result = python $script research-demo run | ConvertFrom-Json
python $script research-demo check $result.conclusion_ref
python $script --markdown research-demo check $result.conclusion_ref |
    Set-Content -Encoding utf8 research-check.md
```

Import `research-check.md` through Studio's Markdown import to see the same report with the exact record references. The JSON command output is the record to use for automation. Keep the demo directory for rechecking inputs and results. Use a new workspace or Git isolation for a separate researcher.

This fixture compares synthetic voltage decay in mV with its analytic solution at a fixed tolerance. Run with `--tolerance-mv 1e-12` to observe a numerical FAIL on the tested float32 implementation. Altering a frozen record in place makes recomputation unavailable. A fresh run always has a distinct execution ID.

The qualification status is UNVERIFIED for this fixture. Running the same evaluator confirms its numerical judgment on the stored values. Formal qualification requires authorization, provenance and whichever review the frozen policy requires. The fixture covers protocol, RunSpec, Run, assessment and conclusion records.
