# Build spatial connectivity

Use positions and a connection rule to select edges; keep topology separate from physical efficacy and from silencing an already connected neuron. These examples target BrainSpikes 0.2.0 in BrainX 2026.10.25.

## Construct a masked Simulator projection

The spatial rule owns neighbor selection inside `Simulator.connect`; `p=1` retains every permitted pair within the mask.

| API | Description |
|---|---|
| `brainspike.spatial.grid(shape, extent=...)` | Create a regular layout; plain extent values use micrometres in this release. |
| `brainspike.spatial.spatial_pairwise_bernoulli(p, mask=..., allow_autapses=...)` | Select pairs by probability and geometry; use `p=1` for a deterministic neighborhood. |
| `brainspike.spatial.circular(radius)` | Restrict source-to-target distance; plain radius values use micrometres. |
| `sim.get_position(population)` | Read physical coordinates to verify the layout. |
| `sim.get_connections(pre, post)` | Read realized edges to verify direction, source/target indexing and self-edge policy. |

```python
import brainspike
import brainstate
import brainunit as u

brainstate.environ.set(precision=64)
sim = brainspike.Simulator(dt=0.1*u.ms)
positions = brainspike.spatial.grid([3, 3], extent=[3.0, 3.0])
neurons = sim.create(brainspike.iaf_psc_alpha, positions=positions)
sim.connect(
    neurons, neurons,
    rule=brainspike.spatial.spatial_pairwise_bernoulli(
        p=1.0, mask=brainspike.spatial.circular(1.01),
        allow_autapses=False,
    ),
    weight=1.0*u.pA, delay=1.0*u.ms, seed=7,
)
coordinates = sim.get_position(neurons)
edges = sim.get_connections(neurons, neurons)
assert coordinates.shape == (9, 2)
assert len(edges) == 24
```

Convert scientific lengths explicitly at this plain-number boundary, for example `float(radius.to_decimal(u.um))`. Keep weights and delays unit-bearing. Open `references/nest-compatible/scripts/spatial_gaussex.py` for probabilistic Gaussian kernels; their random graphs require distributional checks rather than identical edges from different RNG implementations.

## Import a required explicit topology

Use `brainspike.spatial.pairwise_distance(pre_positions, post_positions)` when a native graph or a source-defined model requires explicit pairs. It returns a unit-aware `(pre, post)` distance matrix; apply the declared cutoff and self-edge policy, then preserve paired index order through `brainspike.explicit_edges` or a BrainEvent sparse representation. This dense distance path requires quadratic storage; do not scale it blindly to a large sheet.

Before using an external spatial index, check the Simulator mask path and the routed BrainTools connector. Record the actual missing capability or scale constraint. Compare a small deterministic witness for coordinate units, cutoff inclusivity, self-edges, direction and exact edge sets; reusing the same external topology builder in both witnesses does not validate the replacement.

Open `references/braintools/connectivity.md` for connector-generated pairs, distance-dependent sampling and edge-value ordering. Open `references/nest-compatible/network-building.md` for spatial APIs and connection inspection. Preserve a fixed graph when testing a silent patch unless rewiring is the declared intervention.

## Official sources

- [Spatial network workflow](https://brainx.chaobrain.com/brainspike/nest-style/spatial.html)
- [Pairwise distance](https://brainx.chaobrain.com/brainspike/apis/generated/brainspike.spatial.pairwise_distance.html)
