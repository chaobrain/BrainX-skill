"""Bounded composition, ablations and held-out confirmation for the decay fixture."""

import argparse
import json
import math
import os
from pathlib import Path
from random import Random
import socket
import sys
from time import perf_counter
from uuid import uuid4

sys.dont_write_bytecode = True
from decay_batch import environment, now
from local_decay import evaluation_module
from tree import append_record, digest, make_record, read_tree

COMPOSITION = "cpu-linear-decay-composition/v1"
CONFIRMATION = "cpu-linear-decay-held-out-confirmation/v1"
HELD_OUT = (61, 73)


def baseline(directory, original_ref, run_refs, decay):
    records = read_tree(directory, [original_ref, *run_refs])
    original = records[original_ref]
    policy = records[original["refs"]["protocol"]]["content"]
    if (original["kind"] != "run_spec" or original["content"]["source"].get("decay.py")
            != digest(Path(decay.__file__).read_bytes()) or policy["evaluation"] != decay.EVALUATION):
        raise ValueError("Expected the archived decay comparison and original numerical rule")
    items = {item["id"]: item for item in original["content"]["items"]}
    hosts, observed = set(), set()
    for ref in run_refs:
        record = records[ref]
        if record["kind"] != "run" or record["refs"]["spec"] != original_ref:
            raise ValueError("A discovery Run does not belong to the frozen comparison")
        hosts.add(record["content"]["execution_scope"])
        for item, outcome in record["content"]["outcomes"].items():
            if outcome["status"] == "SUCCEEDED":
                assessment = decay.evaluate(outcome["observation"], **items[item]["parameters"],
                                            tolerance_mv=policy["tolerance_mv"])
                if assessment["result"] != "PASS":
                    raise ValueError("Discovery evidence does not pass its frozen comparison")
                observed.add(item)
    if observed != items.keys():
        raise ValueError("Complete and comparable discovery coverage is required")
    return original, policy, items, sorted(hosts)


def design(directory, original_ref, run_refs, mode):
    decay = evaluation_module()
    original, policy, items, hosts = baseline(directory, original_ref, run_refs, decay)
    seeds = sorted({item["seed"] for item in items.values()})
    if mode == COMPOSITION:
        expected = []
        for seed in seeds:
            fast = items[f"fast-{seed}"]["parameters"]
            slow = items[f"slow-{seed}"]["parameters"]
            if any(fast[key] != slow[key] for key in ("initial_mv", "dt_ms", "steps")):
                raise ValueError("The parent candidates are not comparable")
            for label, weights in (("mixture", (0.5, 0.5)), ("without-fast", (0.0, 1.0)), ("without-slow", (1.0, 0.0))):
                expected.append({"id": f"{label}-{seed}", "condition": label, "seed": seed,
                                  "components": [fast, slow], "weights": list(weights)})
        criteria = {"model": "fixed weighted sum of fast and slow parent trajectories",
                    "controls": ["without-fast", "without-slow"]}
    else:
        if set(seeds) & set(HELD_OUT):
            raise ValueError("Confirmation seeds overlap the discovery comparison")
        expected = [{"id": f"reference-{seed}", "condition": "reference", "seed": seed,
                     "components": [{**items[f"reference-{seeds[0]}"]["parameters"],
                                     "initial_mv": Random(seed).uniform(19.0, 21.0)}],
                     "weights": [1.0]} for seed in HELD_OUT]
        criteria = {"candidate": "reference", "held_out_seeds": list(HELD_OUT),
                    "discovery_hosts": hosts, "required_host_separation": True}
    return original, {
        "method": mode, "environment": environment(), "origin_spec": original_ref,
        "origin_runs": sorted(run_refs), "tolerance_mv": policy["tolerance_mv"], "items": expected,
        "frozen_controls": criteria,
        "source": {Path(__file__).name: digest(Path(__file__).read_bytes()),
                   "decay.py": digest(Path(decay.__file__).read_bytes())},
    }


def prepare(directory, original_ref, run_refs, mode):
    original, content = design(directory, original_ref, run_refs, mode)
    root = original["root"]
    protocol = append_record(directory, make_record(root, "protocol", root, {"parent": original["refs"]["protocol"]},
                             {"scope": mode, "evaluation": "analytic-weighted-voltage/v1",
                              "tolerance_mv": content["tolerance_mv"],
                              "stop": "After every frozen item is observed"}))
    return append_record(directory, make_record("followup-spec", "run_spec", root, {"protocol": protocol}, content))


def evaluate(observation, item, tolerance):
    components, weights = item["components"], item["weights"]
    reference = components[0]
    expected = [math.fsum(w * p["initial_mv"] * math.exp(-step * p["dt_ms"] / p["tau_ms"])
                         for w, p in zip(weights, components, strict=True))
                for step in range(reference["steps"] + 1)]
    if observation["voltage_unit"] != "mV" or len(observation["voltage"]) != len(expected):
        raise ValueError("Observation cannot be compared to the frozen reference")
    error = max(abs(actual - target) for actual, target in zip(observation["voltage"], expected, strict=True))
    return {"item": item["id"], "type": "evaluation", "method": "analytic-weighted-voltage/v1",
            "result": "PASS" if error <= tolerance else "FAIL",
            "max_abs_error_mv": error, "tolerance_mv": tolerance}


def run(directory, spec_ref):
    import jax

    decay = evaluation_module()
    frozen = read_tree(directory, [spec_ref])[spec_ref]
    content = frozen["content"]
    mode = content["method"]
    if frozen["kind"] != "run_spec" or mode not in (COMPOSITION, CONFIRMATION):
        raise ValueError("Unknown follow-up RunSpec")
    _, current = design(directory, content["origin_spec"], content["origin_runs"], mode)
    if content != current:
        raise ValueError("Follow-up inputs or runtime differ from the frozen specification")
    host = socket.gethostname()
    if mode == CONFIRMATION and host in content["frozen_controls"]["discovery_hosts"]:
        raise ValueError("Confirmation must run on a host separate from discovery")
    identity = uuid4().hex
    started = now()
    clock = perf_counter()
    outcomes = {}
    with jax.default_device(jax.devices("cpu")[0]):
        for item in content["items"]:
            try:
                active = [(weight, decay.simulate(**params)["voltage"])
                          for weight, params in zip(item["weights"], item["components"], strict=True) if weight]
                values = [math.fsum(weight * series[index] for weight, series in active)
                          for index in range(len(active[0][1]))]
            except (ArithmeticError, ValueError, RuntimeError) as error:
                outcomes[item["id"]] = {"status": "FAILED", "reason": str(error)}
                continue
            outcomes[item["id"]] = {"status": "SUCCEEDED", "observation": {"voltage_unit": "mV", "voltage": values}}
    elapsed = perf_counter() - clock
    states = {outcome["status"] for outcome in outcomes.values()}
    status = next(iter(states)) if len(states) == 1 else "PARTIAL"
    run_ref = append_record(directory, make_record("followup-run-" + identity, "run", frozen["root"],
                           {"spec": spec_ref}, {"status": status, "execution_id": identity,
                            "backend": "local-cpu", "execution_scope": host, "process_id": os.getpid(),
                            "started_at": started, "recorded_at": now(), "outcomes": outcomes,
                            "selected": list(outcomes), "actual_usage": {"wall_seconds": elapsed}}))
    assessments = []
    for item in content["items"]:
        outcome = outcomes[item["id"]]
        if outcome["status"] != "SUCCEEDED":
            continue
        result = evaluate(outcome["observation"], item, content["tolerance_mv"])
        ref = append_record(directory, make_record("eval-" + item["id"], "assessment", frozen["root"],
                            {"run": run_ref, "protocol": frozen["refs"]["protocol"]}, result))
        assessments.append({"ref": ref, **result})
    report = {"mode": mode, "spec_ref": spec_ref, "run_ref": run_ref, "host": host,
              "origin_runs": content["origin_runs"], "controls": content["frozen_controls"],
              "status": status, "item_statuses": {item: row["status"] for item, row in outcomes.items()},
              "assessments": assessments, "wall_seconds": elapsed, "fixture": True}
    if mode == COMPOSITION:
        report["terminal_differences_mv"] = {
            f"{condition}-{seed}": abs(outcomes[f"mixture-{seed}"]["observation"]["voltage"][-1]
                                       - outcomes[f"{condition}-{seed}"]["observation"]["voltage"][-1])
            for condition in ("without-fast", "without-slow")
            for seed in sorted({item["seed"] for item in content["items"]})
            if outcomes[f"mixture-{seed}"]["status"] == outcomes[f"{condition}-{seed}"]["status"] == "SUCCEEDED"
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("prepare")
    freeze.add_argument("mode", choices=["composition", "confirmation"])
    freeze.add_argument("original")
    freeze.add_argument("--run", action="append", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("spec")
    args = parser.parse_args()
    directory = args.workspace / "research"
    if args.action == "prepare":
        mode = COMPOSITION if args.mode == "composition" else CONFIRMATION
        print(prepare(directory, args.original, args.run, mode))
    else:
        print(json.dumps(run(directory, args.spec), indent=2))


if __name__ == "__main__":
    main()
