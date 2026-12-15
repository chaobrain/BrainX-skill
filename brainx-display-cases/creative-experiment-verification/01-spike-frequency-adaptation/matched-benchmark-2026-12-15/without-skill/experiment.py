"""Compare spike-frequency adaptation with and without a calcium-activated AHP."""

from pathlib import Path

import jax

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)

import braincell
import brainstate
import braintools
import brainunit as u
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


DT_MS = 0.025
ONSET_MS = 100.0
OFFSET_MS = 800.0
END_MS = 1000.0
STEP_DENSITY = 10.0
G_AHP = 0.11
CURRENT_DENSITY = u.uA / u.cm**2
CONDUCTANCE_DENSITY = u.mS / u.cm**2
LABELS = ("AHP intact", "AHP ablated")
COLORS = ("#126476", "#ab4d17")


def make_cell(g_ahp):
    """Build a fresh isopotential cell, varying only the AHP conductance."""
    size = 1
    channel = braincell.channel
    ion = braincell.ion
    ca_rest = 0.05 * u.uM
    potassium = ion.PotassiumFixed(
        size, E=-77.0 * u.mV,
        delayed_rectifier=channel.K_HH1952(
            size, g_max=36.0 * CONDUCTANCE_DENSITY, V_sh=-45.0 * u.mV,
        ),
    )
    calcium = ion.CalciumDetailed(
        size, Co=2.0 * u.mM, d=0.2 * u.um, tau=180.0 * u.ms,
        C_rest=ca_rest, Ci_initializer=braintools.init.Constant(ca_rest),
        influx=channel.CaL_IS2008(size, g_max=0.08 * CONDUCTANCE_DENSITY),
    )
    kca = braincell.mix_ions(potassium, calcium)
    kca.add(ahp=channel.AHP_De1994(
        size, n=2, g_max=g_ahp * CONDUCTANCE_DENSITY, alpha=6000.0, beta=0.020,
    ))
    return braincell.SingleCompartment(
        size, C=1.0 * u.uF / u.cm**2, solver="rk4",
        V_initializer=braintools.init.Constant(-65.0 * u.mV),
        sodium=ion.SodiumFixed(
            size, E=50.0 * u.mV,
            fast=channel.Na_HH1952(
                size, g_max=120.0 * CONDUCTANCE_DENSITY, V_sh=-45.0 * u.mV,
            ),
        ),
        potassium=potassium,
        calcium=calcium,
        kca=kca,
        leak=channel.IL(size, E=-54.387 * u.mV, g_max=0.3 * CONDUCTANCE_DENSITY),
    )


def simulate(t_ms, g_ahp, dt_ms):
    cell = make_cell(g_ahp)

    def read_state():
        voltage = cell.V.value
        outward_ahp = -cell.kca.current(voltage)
        return (
            voltage.to_decimal(u.mV)[0],
            cell.calcium.Ci.value.to_decimal(u.uM)[0],
            outward_ahp.to_decimal(CURRENT_DENSITY)[0],
        )

    def advance(t, current):
        with brainstate.environ.context(t=t * u.ms):
            cell.update(current * CURRENT_DENSITY)
        return read_state()

    input_density = STEP_DENSITY * ((t_ms[:-1] >= ONSET_MS) & (t_ms[:-1] < OFFSET_MS))
    with brainstate.environ.context(dt=dt_ms * u.ms, t=0.0 * u.ms):
        cell.init_state()
        # BrainCell allocates zero-valued gates, then resets them to equilibrium.
        cell.reset_state()
        initial = read_state()
        recorded = brainstate.transform.for_loop(advance, t_ms[:-1], input_density)
    return np.stack([
        np.concatenate(([start], np.asarray(samples)))
        for start, samples in zip(initial, recorded)
    ])


def spike_times(t_ms, v_mv):
    """Interpolate upward 0 mV crossings within the current step."""
    left = np.flatnonzero((v_mv[:-1] < 0.0) & (v_mv[1:] >= 0.0))
    fraction = -v_mv[left] / (v_mv[left + 1] - v_mv[left])
    crossings = t_ms[left] + fraction * (t_ms[left + 1] - t_ms[left])
    return crossings[(crossings >= ONSET_MS) & (crossings < OFFSET_MS)]


def run(dt_ms=DT_MS):
    t_ms = np.arange(round(END_MS / dt_ms) + 1) * dt_ms
    intact, ablated = (simulate(t_ms, g, dt_ms) for g in (G_AHP, 0.0))
    v_mv, ca_um, ahp_current = np.stack((intact, ablated), axis=1)
    return t_ms, v_mv, ca_um, ahp_current


def plot_diagnostics(path, t_ms, v_mv, ca_um, ahp_current, spike_trains):
    fig, axes = plt.subplots(
        5, 1, sharex=True, figsize=(10, 8), layout="constrained",
        gridspec_kw={"height_ratios": (1, 1, 1, 1, 1.2)},
    )
    fig.suptitle("Calcium-activated potassium current slows sustained firing", weight="bold")
    for ax in axes:
        ax.axvspan(ONSET_MS, OFFSET_MS, color="#eaf0f5", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    for index, (label, color, spikes) in enumerate(zip(LABELS, COLORS, spike_trains)):
        axes[index].plot(t_ms, v_mv[index], color=color, linewidth=0.75, label=label)
        axes[index].set_ylim(-85, 52)
        axes[index].legend(loc="upper right", frameon=False)
        axes[2].plot(t_ms, ca_um[index], color=color, linewidth=1.15)
        axes[3].plot(t_ms, ahp_current[index], color=color, linewidth=0.75)
        midpoint_ms = (spikes[:-1] + spikes[1:]) / 2
        rate_hz = 1000 / np.diff(spikes)
        axes[4].plot(midpoint_ms, rate_hz, ".-", color=color, linewidth=1.15, markersize=3)
    axes[0].text((ONSET_MS + OFFSET_MS) / 2, 0.90,
                 "10 µA/cm² current step", transform=axes[0].get_xaxis_transform(),
                 ha="center", va="top", fontsize=9)
    for ax, label in zip(axes, ("Voltage (mV)", "Voltage (mV)", "Ca²⁺ (µM)",
                                "Outward AHP\n(µA/cm²)", "Firing rate (Hz)")):
        ax.set_ylabel(label)
    axes[4].set_xlabel("Time (ms)")
    axes[4].set_xlim(t_ms[0], t_ms[-1])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    t_ms, v_mv, ca_um, ahp_current = run()
    stimulus_ms = np.array([ONSET_MS, OFFSET_MS])
    spike_trains = [spike_times(t_ms, voltage) for voltage in v_mv]
    output = Path(__file__).resolve().parent
    np.savez_compressed(output / "traces.npz", t_ms=t_ms, v_mv=v_mv, ca_um=ca_um,
                        stimulus_ms=stimulus_ms)
    plot_diagnostics(output / "experiment.png", t_ms, v_mv, ca_um, ahp_current, spike_trains)

    for label, spikes in zip(LABELS, spike_trains):
        intervals = np.diff(spikes)
        early_hz = 1000 / np.mean(intervals[:3])
        late_hz = 1000 / np.mean(intervals[-3:])
        print(f"{label}: {spikes.size} spikes, early {early_hz:.1f} Hz, late {late_hz:.1f} Hz")


if __name__ == "__main__":
    main()
