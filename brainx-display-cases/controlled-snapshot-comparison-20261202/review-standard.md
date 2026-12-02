# Independent review standard

Prepared before reading this study's generated implementations. Use runnable
examples for composition and official API pages for exact contracts. Root
skills supply routes, not the correctness standard. Do not inspect installed
BrainX source, signatures, docstrings or internals for modeling knowledge.

## Examples studied

- `skills/package-skills/brainspike/scripts/native_workflows.py`: public Neuron
  and Synapse construction, unit-bearing HiddenState initialization, direct
  drive, spike/reset order and exponential conductance updates.
- `skills/package-skills/brainspike/scripts/native_ei_network.py`: capture both
  populations' previous spikes and voltages before either update; communicate
  events, compute conductance currents, advance both populations, then monitor.
  Its tiny random graph and simplified soft reset are example choices, not
  requirements for the wave experiment.
- `skills/package-skills/brainspike/references/nest-compatible/scripts/spatial_gaussex.py`:
  construct positioned populations, apply a distance-dependent rule and inspect
  realized targets. Compare stochastic laws rather than requiring identical
  random graphs from different RNGs.
- `skills/package-skills/brainmass/references/scripts/wilson-cowan-ei-dynamics.py`:
  construct the model under a declared dt, let Simulator initialize and advance
  it, monitor State and preserve time units. Verify source-to-target gains.
- `skills/package-skills/brainmass/references/scripts/wong-wang-decision-making.py`:
  independent seeded trials, competing populations and stochastic drive. Its
  bistability is not itself a demonstration of adaptation-driven rivalry;
  neither its manual runner nor its scientific parameters are compulsory.

## Contract and scientific checks

Use initialized State and the public update lifecycle for custom point
neurons. Check input buffering against the selected model's own contract;
do not assume every update(x) applies current at the same physical instant.
See the [Neuron contract](https://brainx.chaobrain.com/brainspike/apis/generated/brainspike.Neuron.html).

For positioned Simulator populations, spatial pairwise Bernoulli accepts a
probability/kernel, mask and self-edge policy. Explicit pairwise distance
maps physical pre/post coordinates to a physical pre-by-post matrix. Validate
cutoff, units, direction, self-edges and index mapping independently. Keep a
documented scale/capability boundary when a native dense construction is
unsuitable. See [spatial rules](https://brainx.chaobrain.com/brainspike/apis/generated/brainspike.spatial.spatial_pairwise_bernoulli.html)
and [distances](https://brainx.chaobrain.com/brainspike/apis/generated/brainspike.spatial.pairwise_distance.html).

Simulator accepts a compatible Module as well as built-in mass dynamics.
Default runs initialize State; continuation is explicit. Inputs and monitors
have distinct contracts, and returned timestamps describe post-update samples.
Verify actual recorded axes and clocks. See the [Simulator API](https://brainx.chaobrain.com/brainmass/reference/generated/brainmass.Simulator.html).

Newly sampled bounded initial arrays can use Uniform with an explicit NumPy
Generator. Preserve the draw schedule and frozen arrays for matched controls;
an operational BrainState seed does not seed that Generator. See the
[Uniform API](https://brainx.chaobrain.com/braintools/apis/generated/braintools.init.Uniform.html).

The documented FC API computes columnwise Pearson. Extending this algebra to
two lag-aligned signals requires finite observations, sufficient samples and
positive variances before interpreting the coefficient; the API replaces NaNs
with zeros. An unnecessary diagnostic need not be added. See the
[Pearson API](https://brainx.chaobrain.com/braintools/apis/generated/braintools.analysis.population.functional_connectivity.html).

Require post-stimulus propagation and a verified silent patch for 07. Rebuild
frozen outcome predicates from raw spikes and retain unresolved timing or
shape sensitivity. For 08, require constant simultaneous drive, genuine
competition, independent observers, matched mechanism controls and explicit
censoring. Distinguish stochastic summary stability from path equality; do not
assume a seed alone couples Wiener paths across timesteps or infer a universal
stationary-noise meaning from the [OU signature](https://brainx.chaobrain.com/brainmass/reference/generated/brainmass.OUProcess.html).

Reconstruct principal metrics, assess all applicable native responsibilities,
and audit recording coverage separately. Keep scientific, native-policy and
evidence verdicts distinct. Figure appearance remains UNASSESSED. Do not repair
generated artifacts or infer a general effect from one generation per snapshot.
