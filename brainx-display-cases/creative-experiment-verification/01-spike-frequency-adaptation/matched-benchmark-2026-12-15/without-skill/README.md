# Spike-frequency adaptation during a steady current step

Run `python experiment.py` from this directory. It writes `experiment.png` and
`traces.npz`. The archive contains `t_ms` (40,001 samples), `v_mv` and `ca_um`
(2 × 40,001, with rows ordered intact then ablated), and `stimulus_ms` ([100, 800]).
The injected current density is zero before 100 ms, 10 µA/cm² for the next
700 ms, and zero again through 1000 ms. The shaded region in the figure marks
the step.

## Model and intervention

The model is one BrainCell isopotential compartment with a capacitance density
of 1 µF/cm². Hodgkin–Huxley sodium and delayed-rectifier potassium channels
generate the spikes, with maximum conductance densities of 120 and 36 mS/cm²
and reversal potentials of +50 and −77 mV. The leak is 0.3 mS/cm² with a
reversal of −54.387 mV. The maximum L-type calcium conductance is 0.08 mS/cm².
Inward calcium current feeds a 0.2 µm submembrane shell, and calcium relaxes
toward 0.05 µM with a 180 ms time constant. BrainCell computes calcium reversal
from internal calcium and 2 mM external calcium.

Calcium opens the potassium afterhyperpolarization (AHP) channel. Its outward
current density is `g_AHP * p² * (V − E_K)`, where the gate's opening rate
increases with the square of intracellular calcium. The intact maximum
conductance is 0.11 mS/cm². The ablation sets it to zero and keeps the calcium
dynamics, AHP gate, other parameters, initial state, and input identical.
Both trials start at −65 mV and 0.05 µM calcium, with gates initialized at
equilibrium for those values.

## Observed contrast

- **Intact:** 40 spikes. Firing slowed from **63.9 to 56.3 Hz** as calcium
  accumulated and the outward AHP current grew, increasing the time needed to
  depolarize to the next spike.
- **Ablated:** 48 spikes. Firing stayed near **68 Hz** (67.9 to 68.3 Hz).
  Calcium still accumulated, but it could no longer drive the AHP current.

Spike times are linearly interpolated upward crossings of 0 mV during the
step. The figure plots the reciprocal of each interspike interval at its
midpoint. The reported early and late rates use the reciprocal of the mean of
the first and last three intervals, respectively.

## Reproducibility

The script uses fixed-step RK4 at 0.025 ms in double precision on CPU, with
BrainState for the time loop, BrainUnit for physical units, and no random input
or initialization. Verified locally with Python 3.13.17, BrainCell 0.2.0,
BrainState 0.6.0, BrainUnit 0.6.0, and JAX 0.12.0.1. Both baselines were
spike-free. Halving the step preserved both spike counts and moved spike times
by less than 0.0001 ms. Two runs produced byte-identical outputs.
