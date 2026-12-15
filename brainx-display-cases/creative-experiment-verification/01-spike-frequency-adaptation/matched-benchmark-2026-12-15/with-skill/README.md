# Calcium-dependent spike-frequency adaptation

With the AHP current present, the median interval between spikes grew from **15.30 ms** in the first 100 ms of the current step to **19.24 ms** in the last 100 ms. With the AHP current removed, the medians were **14.18 ms** in both windows. The intact and ablated conditions produced **28** and **36** spikes over the 500 ms pulse.

![Voltage, intracellular calcium and interspike intervals for both conditions](experiment.png)

Each spike opens voltage-gated calcium channels. Calcium clears slowly enough to accumulate across successive spikes. This recruits an outward calcium-activated potassium current, which delays the next spike. Calcium still accumulates after ablation, but its effect through this potassium current is gone and firing settles to a nearly constant rate.

## Model and protocol

The BrainCell teaching model uses one isopotential compartment with 1 µF/cm² capacitance. Maximum conductance densities in mS/cm² are 120 for HH1952 sodium, 36 for HH1952 delayed-rectifier potassium, 0.03 for leak, and 5 for CaL_IS2008 calcium. Sodium, potassium, and leak reversal potentials are +50, −77, and −54.387 mV. Calcium influx feeds a 0.5 µm shell with an 80 ms clearance time and a 0.05 µM resting target. The calcium reversal potential follows intracellular calcium.

Both runs start at −75 mV and 0.24 µM calcium with the same channel initialization. The current is −0.5 µA/cm² during the first 50 ms, 10 µA/cm² from 50 to 550 ms, and −0.5 µA/cm² until 600 ms. The only changed parameter is the maximum conductance of the calcium-activated potassium channel, AHP_De1994. It is 0.40 mS/cm² with the current present and zero in the ablation. The selected conductance gives sustained adaptation in this phenomenological model. Stronger settings in the exploratory sweep produced bursts and long pauses.

## Reproduce and verify

Run `python experiment.py` from this directory with the installed BrainCell, BrainState, BrainTools, BrainUnit, JAX, NumPy, and Matplotlib. The script uses deterministic CPU execution, no random draws, and coupled exponential Euler at 0.01 ms. Spikes are upward crossings of +20 mV with linear interpolation between samples. Each median uses intervals entirely inside its window. In the figure, each interval is plotted at the second spike.

The script writes `experiment.png` and `traces.npz`. The archive contains `t_ms` with 60,001 samples including the initial state, `v_mv` and `ca_um` with shape (2, 60,001) in intact-then-ablated order, and `stimulus_ms = [50, 550]`. Both baselines were spike-free. Halving the timestep preserved both spike counts and shifted matched spike times by less than 0.001 ms.
