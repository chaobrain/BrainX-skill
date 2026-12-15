"""Replay both generated implementations and apply identical scientific checks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil


def replay(workspace):
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu", MPLBACKEND="Agg")
    runs = []
    for repetition in range(3):
        for name in ("traces.npz", "experiment.png"):
            (workspace / name).unlink(missing_ok=True)
        start = time.perf_counter()
        with (workspace.parent / f"replay-{repetition + 1}.log").open("wb") as log:
            proc = subprocess.Popen([sys.executable, "experiment.py"], cwd=workspace,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            process_info = psutil.Process(proc.pid)
            peak = 0
            while proc.poll() is None:
                try:
                    peak = max(peak, process_info.memory_info().peak_wset)
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.02)
            runs.append({"elapsed_s": round(time.perf_counter() - start, 3),
                         "peak_working_set_mib": round(peak / 2**20, 1),
                         "exit": proc.wait()})
        trace = workspace / "traces.npz"
        if trace.exists():
            runs[-1]["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        if runs[-1]["exit"] != 0:
            break
    return runs


def spikes_at_zero(time_ms, voltage_mv):
    idx = np.flatnonzero((voltage_mv[:-1] < 0) & (voltage_mv[1:] >= 0))
    frac = -voltage_mv[idx] / (voltage_mv[idx + 1] - voltage_mv[idx])
    return time_ms[idx] + frac * np.diff(time_ms)[idx]


def verify(path):
    with np.load(path, allow_pickle=False) as traces:
        t, voltage, calcium, window = (traces[key] for key in
                                       ("t_ms", "v_mv", "ca_um", "stimulus_ms"))
    assert t.ndim == 1 and voltage.shape == calcium.shape == (2, len(t))
    assert window.shape == (2,) and t[0] < window[0] < window[1] <= t[-1]
    assert np.all(np.diff(t) > 0)
    assert all(np.all(np.isfinite(x)) for x in (t, voltage, calcium))
    assert np.all(calcium >= 0)
    onset, offset = window
    stim = (t >= onset) & (t < offset)
    summaries = []
    for v, ca in zip(voltage, calcium):
        spikes = spikes_at_zero(t, v)
        isi = np.diff(spikes[(onset <= spikes) & (spikes < offset)])
        assert len(isi) >= 6, "Need at least seven spikes to compare early and late intervals."
        quarter = max(3, len(isi) // 4)
        early = float(np.median(isi[:quarter]))
        late = float(np.median(isi[-quarter:]))
        summaries.append({
            "baseline_spikes": int(np.sum(spikes < onset)),
            "stimulus_spikes": len(isi) + 1,
            "first_isi_ms": round(float(isi[0]), 3),
            "last_isi_ms": round(float(isi[-1]), 3),
            "early_median_isi_ms": round(early, 3),
            "late_median_isi_ms": round(late, 3),
            "late_early_ratio": round(late / early, 4),
            "baseline_ca_um": round(float(ca[np.flatnonzero(t < onset)[-1]]), 6),
            "peak_stim_ca_um": round(float(np.max(ca[stim])), 6),
        })
    intact, ablated = summaries
    checks = {
        "stimulus_at_least_500_ms": bool(offset - onset >= 500),
        "quiet_baseline": all(s["baseline_spikes"] == 0 for s in summaries),
        "intact_median_isi_rises_at_least_15_pct": intact["late_early_ratio"] >= 1.15,
        "ablated_median_isi_stays_within_10_pct": 0.90 <= ablated["late_early_ratio"] <= 1.10,
        "ablation_reduces_isi_ratio_at_least_0_15": intact["late_early_ratio"] - ablated["late_early_ratio"] >= 0.15,
        "ablation_increases_spike_count": ablated["stimulus_spikes"] > intact["stimulus_spikes"],
        "calcium_rises_with_intact_ahp": intact["peak_stim_ca_um"] > intact["baseline_ca_um"],
    }
    return {"stimulus_ms": window.tolist(), "dt_ms_median": float(np.median(np.diff(t))),
            "intact": intact, "ablated": ablated, "trace_checks": checks}


def compare(source, stage):
    results = {}
    for arm in ("with-skill", "without-skill"):
        workspace = stage / arm / "workspace"
        workspace.mkdir(parents=True)
        shutil.copyfile(source / arm / "experiment.py", workspace / "experiment.py")
        runs = replay(workspace)
        result = {"runs": runs}
        if len(runs) == 3 and all(run["exit"] == 0 for run in runs):
            result["median_elapsed_s"] = statistics.median(run["elapsed_s"] for run in runs)
            result["median_peak_working_set_mib"] = statistics.median(
                run["peak_working_set_mib"] for run in runs)
            try:
                result.update(verify(workspace / "traces.npz"))
                hashes = [run.get("trace_sha256") for run in runs]
                result["traces_byte_identical"] = None not in hashes and len(set(hashes)) == 1
            except (AssertionError, ValueError, KeyError, OSError) as error:
                result["trace_error"] = str(error) or type(error).__name__
        results[arm] = result
    return results


def main():
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="brainx-sfa-replay-") as working:
        print(json.dumps(compare(source, Path(working)), indent=2))


if __name__ == "__main__":
    main()
