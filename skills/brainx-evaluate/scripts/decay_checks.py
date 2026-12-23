"""Objective checks for the bounded voltage-decay experiments."""

from math import isfinite

import numpy as np
from scipy import stats


def stagnation(losses, rule):
    if rule is None:
        return {"result": "UNKNOWN", "reason": "No frozen stagnation rule"}
    window = rule["window"]
    if len(losses) <= window:
        return {"result": "PENDING", "rule": rule}
    if not all(isfinite(loss) for loss in losses):
        return {"result": "UNKNOWN", "reason": "Incomparable loss values"}
    best_before = min(losses[:-window])
    gain = best_before - min(best_before, *losses[-window:])
    return {"result": "STAGNATED" if gain <= rule["max_gain"] else "PROGRESS",
            "gain_mv2": gain, "rule": rule}


def intervention(control, treatment, minimum_drop_mv):
    if any(row["status"] != "SUCCEEDED" for row in (control, treatment)):
        return {"result": "UNASSESSED", "reason": "A required observation failed technically"}
    checks = [row["numerical_check"]["result"] for row in (control, treatment)]
    if checks != ["PASS", "PASS"]:
        return {"result": "UNASSESSED", "reason": "The observations failed their numerical checks"}
    control_mv, treatment_mv = (row["samples"]["voltage"][-1] for row in (control, treatment))
    # Bound the contrast by both runs' frozen numerical tolerances.
    width = sum(row["numerical_check"]["tolerance_mv"] for row in (control, treatment))
    effect = treatment_mv - control_mv
    low, high = effect - width, effect + width
    threshold = -minimum_drop_mv
    result = "REFUTED" if low > threshold else "SUPPORTED" if high <= threshold else "INCONCLUSIVE"
    return {"result": result, "contrast_mv": effect, "numerical_interval_mv": [low, high],
            "predicted_max_mv": threshold}


def equivalence(differences, rule):
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if n != rule["pairs"] or not np.all(np.isfinite(values)):
        raise ValueError("Expected all frozen finite paired differences")
    alpha, margin = rule["alpha"], rule["margin_mv"]
    observed = stats.ttest_1samp(values, popmean=0)
    interval = observed.confidence_interval(confidence_level=1 - 2 * alpha)
    low, high = float(interval.low), float(interval.high)

    # Monte Carlo design power for the paired t equivalence test under true mean zero.
    rng = np.random.default_rng(rule["power_seed"])
    draws = rng.normal(0, rule["design_sd_mv"], (rule["power_trials"], n))
    means = draws.mean(axis=1)
    half_widths = stats.t.ppf(1 - alpha, n - 1) * draws.std(axis=1, ddof=1) / np.sqrt(n)
    successes = int(np.count_nonzero((means - half_widths > -margin) & (means + half_widths < margin)))
    power = stats.binomtest(successes, rule["power_trials"])
    power_interval = power.proportion_ci(method="wilson")
    adequate = bool(power_interval.low >= rule["minimum_power"])
    return {"result": "EQUIVALENT" if adequate and -margin < low and high < margin else "INCONCLUSIVE",
            "mean_mv": float(values.mean()), "interval_mv": [low, high], "p_difference": float(observed.pvalue),
            "design_power": float(power.statistic),
            "power_interval": [float(power_interval.low), float(power_interval.high)],
            "power_successes": successes, "adequate_power": adequate, "rule": rule}
