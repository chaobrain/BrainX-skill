"""Simulate calcium-dependent firing-rate adaptation under matched current steps."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import braincell
import brainstate
import braintools
import brainunit as u
import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STIMULUS_MS = (50.0, 550.0)
END_MS = 600.0
DT_MS = 0.01
AHP_DENSITY = 0.40
SPIKE_THRESHOLD_MV = 20.0
CONDUCTANCE_DENSITY = u.mS / u.cm**2
CURRENT_DENSITY = u.uA / u.cm**2
LABELS = ("AHP present", "AHP ablated")
COLORS = ("#00747b", "#b34e1e")


class AdaptingCell(braincell.SingleCompartment):
    """Hodgkin-Huxley spiking with L-type influx and calcium-activated K⁺ feedback."""

    def __init__(self, g_ahp):
        size = g_ahp.shape
        super().__init__(
            size,
            C=1.0 * u.uF / u.cm**2,
            V_initializer=braintools.init.Constant(-75.0 * u.mV),
            V_th=SPIKE_THRESHOLD_MV * u.mV,
            solver="exp_euler",
        )
        self.na = braincell.ion.SodiumFixed(size, E=50.0 * u.mV)
        self.na.add(INa=braincell.channel.Na_HH1952(size, g_max=120.0 * CONDUCTANCE_DENSITY))
        self.k = braincell.ion.PotassiumFixed(size, E=-77.0 * u.mV)
        self.k.add(IK=braincell.channel.K_HH1952(size, g_max=36.0 * CONDUCTANCE_DENSITY))
        self.ca = braincell.ion.CalciumDetailed(
            size, C_rest=5.0e-5 * u.mM, tau=80.0 * u.ms, d=0.5 * u.um
        )
        self.ca.add(ICaL=braincell.channel.CaL_IS2008(size, g_max=5.0 * CONDUCTANCE_DENSITY))
        self.kca = braincell.MixIons(self.k, self.ca)
        self.kca.add(IAHP=braincell.channel.AHP_De1994(size, g_max=g_ahp))
        self.leak = braincell.channel.IL(
            size, E=-54.387 * u.mV, g_max=0.03 * CONDUCTANCE_DENSITY
        )


def simulate(dt_ms=DT_MS, ahp_density=AHP_DENSITY):
    """Return a common time axis and condition-major voltage and calcium."""
    onset, offset = STIMULUS_MS
    cell = AdaptingCell(u.math.asarray([ahp_density, 0.0]) * CONDUCTANCE_DENSITY)
    dt = dt_ms * u.ms
    holding = -0.5 * CURRENT_DENSITY

    def step(t, current):
        with brainstate.environ.context(t=t):
            cell.update(current)
        return cell.V.value, cell.ca.Ci.value

    with brainstate.environ.context(dt=dt):
        cell.init_state()
        initial_v = cell.V.value
        initial_ca = cell.ca.Ci.value
        protocol = braintools.input.Constant([
            (holding, onset * u.ms),
            (10.0 * CURRENT_DENSITY, (offset - onset) * u.ms),
            (holding, (END_MS - offset) * u.ms),
        ])
        current = protocol()
        n_steps = round(END_MS / dt_ms)
        assert current.shape == (n_steps,)
        voltage, calcium = brainstate.transform.for_loop(
            step, u.math.arange(n_steps) * dt, current
        )

    # The first sample is the initial state. Each update lands at the next time.
    t_ms = np.arange(n_steps + 1) * dt_ms
    v_mv = np.vstack([initial_v.to_decimal(u.mV), voltage.to_decimal(u.mV)]).T
    ca_um = 1000.0 * np.vstack([initial_ca.to_decimal(u.mM), calcium.to_decimal(u.mM)]).T
    return t_ms, v_mv, ca_um


def spike_times(t_ms, v_mv):
    """Detect upward crossings of +20 mV and interpolate their times."""
    below = v_mv[:-1] < SPIKE_THRESHOLD_MV
    crossing = np.flatnonzero(below & (v_mv[1:] >= SPIKE_THRESHOLD_MV))
    fraction = (SPIKE_THRESHOLD_MV - v_mv[crossing]) / (
        v_mv[crossing + 1] - v_mv[crossing]
    )
    return t_ms[crossing] + fraction * (t_ms[crossing + 1] - t_ms[crossing])


def pulse_spikes(t_ms, v_mv):
    onset, offset = STIMULUS_MS
    events = [spike_times(t_ms, trace) for trace in v_mv]
    assert all(np.all(times >= onset) for times in events), "Pre-stimulus spike"
    return [times[(times >= onset) & (times < offset)] for times in events]


def plot_experiment(t_ms, v_mv, ca_um, events):
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 7.5), layout="constrained")
    onset, offset = STIMULUS_MS
    fig.suptitle("Calcium-dependent slowing during a steady current step", weight="bold")

    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        axes[i].plot(t_ms, v_mv[i], color=color, linewidth=0.9)
        axes[i].set(ylabel=f"{label}\nVoltage (mV)", ylim=(-85, 55))
        style = "-" if i == 0 else "--"
        axes[2].plot(t_ms, ca_um[i], style, color=color, linewidth=1.3, label=label)
        axes[3].plot(events[i][1:], np.diff(events[i]), style, marker="o",
                     color=color, linewidth=1.2, markersize=3.5)

    axes[0].set_title("Shading marks the 10 µA/cm² step", loc="left", fontsize=10)
    axes[2].set_ylabel("Intracellular Ca²⁺ (µM)")
    axes[2].legend(loc="upper left", frameon=False)
    axes[3].set(xlabel="Time (ms)", ylabel="Interspike interval (ms)", xlim=(0, END_MS))
    for axis in axes:
        axis.axvspan(onset, offset, color="#e8ecf2", alpha=0.55, zorder=0)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    fig.savefig("experiment.png", dpi=180)
    plt.close(fig)


def main():
    assert jax.default_backend() == "cpu"
    t_ms, v_mv, ca_um = simulate()
    assert v_mv.shape == ca_um.shape == (2, t_ms.size)
    assert np.isfinite(v_mv).all() and np.isfinite(ca_um).all()
    assert np.all(ca_um > 0.0)
    assert v_mv[0, 0] == v_mv[1, 0] and ca_um[0, 0] == ca_um[1, 0]
    events = pulse_spikes(t_ms, v_mv)

    np.savez_compressed(
        "traces.npz",
        t_ms=t_ms,
        v_mv=v_mv,
        ca_um=ca_um,
        stimulus_ms=np.array(STIMULUS_MS),
    )
    plot_experiment(t_ms, v_mv, ca_um, events)
    print(f"Backend: {jax.default_backend()}. Step size: {DT_MS} ms.")
    for label, times in zip(LABELS, events):
        intervals = np.diff(times)
        print(f"{label}: {len(times)} spikes, first ISI {intervals[0]:.2f} ms, "
              f"last ISI {intervals[-1]:.2f} ms")


if __name__ == "__main__":
    main()
