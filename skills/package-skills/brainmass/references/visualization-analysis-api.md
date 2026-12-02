# Visualization and analysis

Use this reference when plotting BrainMass results or computing sample-by-signal Pearson similarity, time-series, functional-connectivity, functional-connectivity-dynamics, and spectral summaries. Keep scientific metric computation in Braintools and use `brainmass.viz` as the thin optional plotting layer.

## Plot results

`brainmass.viz` imports matplotlib lazily. Install the BrainMass visualization extra before using it; core `brainmass` imports do not require matplotlib.

| API | Description |
|---|---|
| `brainmass.viz.plot_timeseries(signal, ts=None, labels=None, ax=None, ...)` | Plot one or more time-major regional or sensor trajectories; it accepts unit-aware signal and time inputs. |
| `brainmass.viz.plot_phase_portrait(x, y, ax=None, ...)` | Plot one State variable against another for oscillator or attractor inspection. |
| `brainmass.viz.plot_connectivity(matrix, labels=None, ax=None, ...)` | Plot any square structural, functional, FCD, or regime matrix as a heatmap. |
| `brainmass.viz.plot_functional_connectivity(data, is_matrix=False, labels=None, ax=None, ...)` | Compute FC from a trajectory or plot an existing matrix when `is_matrix=True`. |
| `brainmass.viz.plot_power_spectrum(signal, dt, ax=None, loglog=False, ...)` | Compute and plot the PSD of one one-dimensional signal with sampling interval `dt`. |

Every helper accepts `ax=` and returns the `matplotlib.axes.Axes` it drew on. Pass axes explicitly when composing figures.

Treat `imshow(..., extent=...)` bounds as cell edges, not sampled centers. For uniform centers `q_i=q_0+iΔ`, use edges `q_0−Δ/2` and `q_{N−1}+Δ/2`; align transpose, `origin`, and decoder overlays to those coordinates, including periodic wrapping. Verify array-index-to-plot-coordinate pairs numerically; successful export does not establish alignment. See the [official image-extent contract](https://matplotlib.org/stable/users/explain/artists/imshow_extent.html).

## Compute standard summaries

The FC, FCD, and PSD examples require BrainTools 0.4.0 or newer and use
`braintools.analysis`.

Strip units explicitly before a metric that operates on scale-free raw arrays. Keep the sampling interval and labels separately.

| API | Description |
|---|---|
| `braintools.analysis.population.functional_connectivity(activities)` | Compute the square pairwise Pearson matrix across columns of a `(time, signals)` array; check axes and undefined values before use. |
| `braintools.analysis.population.functional_connectivity_dynamics(activities, window_size=30, step_size=5)` | Correlate windowed FC matrices to return an `(n_window, n_window)` FCD matrix; specify the window and step in recorded samples. |
| `braintools.analysis.spectral.power_spectral_density(lfp, dt, nperseg=None, noverlap=None, freq_range=None)` | Use for a one-sided Welch PSD of a `(time,)` or `(time, channels)` signal; pass `dt` as a time `Quantity` or a float in seconds, and it returns frequencies in Hz plus PSD shaped `(frequency,)` or `(frequency, channels)`. |
| `brainmass.objectives.fc_corr()` | Score correlation between prediction and target FC without manually recomputing the comparison logic. |
| `brainmass.objectives.fcd_distribution(fcd_matrix, ...)` | Estimate the off-diagonal FCD value distribution used by distributional FCD objectives. |

## Compute a two-signal diagnostic

Pearson correlation operates on aligned observation columns. Use the same API
for a noise-lag check or structure/function edge-pair comparison; name the
actual statistic rather than implying anatomical or causal connectivity.

| API | Description |
|---|---|
| `braintools.analysis.population.functional_connectivity(observations)[0, 1]` | Use for two unweighted aligned signals. Stack them as `(observations, 2)` and check that all values are finite and each column contains at least two distinct values. |

```python
import braintools
import brainunit as u

noise = u.math.asarray([0.2, 0.1, 0.4, 0.3, 0.5, 0.2])
observations = u.math.stack([noise[:-1], noise[1:]], axis=1)
valid = (
    observations.shape[0] >= 2
    and bool(u.math.all(u.math.isfinite(observations)))
    and bool(u.math.all(u.math.any(observations != observations[0], axis=0)))
)
lag1_correlation = (
    float(braintools.analysis.population.functional_connectivity(observations)[0, 1])
    if valid else float("nan")
)
```

Check for constant columns by comparing values directly, since rounding in a
variance reduction can yield a positive result for identical values. Preserve
the validity flag because BrainTools 0.4.0 replaces NaNs with zero and sets
the diagonal to one. Check centering, precision and the observation axis
on a small witness before replacing a source-defined statistic. For weighted
or matrix-triangle correlation, open `references/braintools/metric.md` for the
dedicated APIs. See the [official Pearson contract](https://brainx.chaobrain.com/braintools/apis/generated/braintools.analysis.population.functional_connectivity.html).

## Canonical analysis workflow

```python
import brainmass
import brainstate
import brainunit as u
import braintools
import numpy as np

dt = 0.1 * u.ms
brainstate.environ.set(dt=dt)
brainstate.random.seed(0)

connectome = brainmass.datasets.load_dataset("example_connectome")
n_region = connectome.weights.shape[0]
node = brainmass.HopfStep(
    in_size=n_region,
    a=0.1,
    w=0.3,
    noise_x=brainmass.OUProcess(
        n_region,
        sigma=0.1,
        tau=10.0 * u.ms,
    ),
)
network = brainmass.Network(
    node,
    conn=connectome.weights,
    distance=connectome.distances,
    speed=10.0 * u.mm / u.ms,
    coupling="diffusive",
    coupled_var="x",
    k=0.5,
)
result = brainmass.Simulator(network, dt=dt).run(
    4000.0 * u.ms,
    monitors=lambda model: model.node.x.value,
    transient=400.0 * u.ms,
    sample_every=10,
)

signal = u.get_magnitude(result["output"])
fc = braintools.analysis.population.functional_connectivity(signal)
fcd = braintools.analysis.population.functional_connectivity_dynamics(
    signal,
    window_size=100,
    step_size=20,
)

assert fc.shape == (n_region, n_region)
assert fcd.ndim == 2 and fcd.shape[0] == fcd.shape[1]
```

`sample_every=10` records every 1 ms when `dt=0.1 ms`; use the recorded `ts` difference as the analysis sampling interval rather than the integration `dt`.

## Compare with data

Use the same preprocessing, region order, duration policy, and sampling rate before comparing summaries.

```python
target = brainmass.datasets.load_dataset("example_signal")
score = brainmass.objectives.fc_corr()(
    signal,
    target.signal,
)
assert np.isfinite(float(score))
```

Use `as_loss=True` only when the score is passed to a minimizer. A high FC score does not validate spectra, FCD, amplitudes, or parameter plausibility.

## Analyze spectra

Use one channel at a time unless the metric explicitly accepts multichannel input.

```python
record_dt = result["ts"][1] - result["ts"][0]
frequencies, power = braintools.analysis.spectral.power_spectral_density(
    signal[:, 0],
    record_dt,
)
assert frequencies.shape == power.shape
```

The returned frequencies are in hertz. A plain numeric `dt` is always interpreted in seconds; do not pass a value expressed in milliseconds without its unit. Use the difference between recorded timestamps because `sample_every` can make it differ from the integration step.

Freeze a signal-amplitude or in-band-power floor before inspecting condition outcomes. Report the dominant frequency as undefined below that floor: `argmax` always selects a bin even when the trace contains no scientifically identifiable oscillation. Choose `nperseg` deliberately when the default resolution cannot distinguish the claimed frequency band.

## Common failures

- Computing FC over the region axis instead of the time axis.
- Comparing matrices whose region labels are in different orders.
- Using integration `dt` after `sample_every` changed the recorded sampling interval.
- Treating FCD as static FC or fitting the full matrix when the intended target is its off-diagonal distribution.
- Plotting a unit-bearing `Quantity` by implicit NumPy conversion instead of using `brainmass.viz` or `u.get_magnitude`.
- Claiming scientific validation from a single summary.

## Official sources

- [BrainTools analysis API](https://brainx.chaobrain.com/braintools/apis/analysis.html)
- [BrainMass visualization API](https://brainx.chaobrain.com/brainmass/reference/viz.html)
- [BrainMass results analysis guide](https://brainx.chaobrain.com/brainmass/howto/analyze_results.html)
