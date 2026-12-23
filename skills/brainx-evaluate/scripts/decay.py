"""Compare a unit-aware linear decay trajectory with its analytic solution."""

import math

METHOD = "brainstate-linear-voltage-decay/v1"
EVALUATION = "analytic-linear-voltage-decay/v1"
MAX_STEPS = 256


def simulate(initial_mv, tau_ms, dt_ms, steps):
    import brainstate
    import brainunit as u
    import jax.numpy as jnp

    if not all(math.isfinite(x) for x in (initial_mv, tau_ms, dt_ms)):
        raise ValueError("Initial voltage, time constant and time step must be finite")
    if not (0 < dt_ms <= tau_ms and type(steps) is int and 0 < steps <= MAX_STEPS):
        raise ValueError("Expected 0 < dt <= tau and a bounded positive step count")

    def drift(voltage):
        return -voltage / tau

    def advance(voltage, _):
        voltage = brainstate.nn.exp_euler_step(drift, voltage)
        return voltage, voltage.to_decimal(u.mV)

    initial = jnp.asarray(initial_mv, dtype=jnp.float32)
    tau = tau_ms * u.ms
    with brainstate.environ.context(dt=dt_ms * u.ms):
        _, trajectory = brainstate.transform.scan(advance, initial * u.mV, None, length=steps)
    values = jnp.concatenate((initial[None], trajectory)).tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Simulation produced a non-finite value")
    return {"voltage_unit": "mV", "voltage": values}


def evaluate(observation, *, initial_mv, tau_ms, dt_ms, steps, tolerance_mv):
    if not math.isfinite(tolerance_mv) or tolerance_mv <= 0:
        raise ValueError("Tolerance must be finite and positive")
    values = observation.get("voltage", [])
    valid = (
        observation.get("voltage_unit") == "mV"
        and isinstance(values, list) and len(values) == steps + 1
        and all(type(value) in (int, float) and math.isfinite(value) for value in values)
    )
    if not valid:
        return {"type": "evaluation", "result": "INCONCLUSIVE",
                "method": EVALUATION, "reason": "Missing or incompatible voltage samples"}
    error = max(abs(value - initial_mv * math.exp(-step * dt_ms / tau_ms))
                for step, value in enumerate(values))
    return {"type": "evaluation", "result": "PASS" if error <= tolerance_mv else "FAIL",
            "method": EVALUATION, "max_abs_error_mv": error, "tolerance_mv": tolerance_mv}
