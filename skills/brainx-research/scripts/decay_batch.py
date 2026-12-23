"""Run, review and record decisions for a bounded CPU decay comparison."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
from random import Random
import socket
import sys
from time import perf_counter
from uuid import uuid4

sys.dont_write_bytecode = True
from frontier import ACTIONS, frontier, markdown
from local_decay import evaluation_module
from tree import append_record, digest, encode, make_record, read_tree

METHOD = "cpu-linear-decay-comparison/v1"
TOLERANCE = 1e-4
CANDIDATES = {"fast": 5.0, "reference": 10.0, "slow": 20.0}
SEEDS = (17, 29)


def now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    return {"python": sys.version.split()[0],
            **{name: version(name) for name in ("brainstate", "brainunit", "jax", "jaxlib")},
            "device": "cpu"}


def source(decay):
    here = Path(__file__)
    paths = (here, here.with_name("tree.py"), here.with_name("frontier.py"), Path(decay.__file__))
    return {path.name: digest(path.read_bytes()) for path in paths}


def design():
    return [{"id": f"{candidate}-{seed}", "candidate": candidate, "seed": seed, "parameters": {
                "initial_mv": Random(seed).uniform(19.0, 21.0),
                "tau_ms": tau, "dt_ms": 0.1, "steps": 12,
            }}
            for candidate, tau in CANDIDATES.items() for seed in SEEDS]


def prepare(directory):
    decay = evaluation_module()
    policy = {"scope": "Synthetic CPU comparison fixture",
              "objective": "Compare each finite trajectory with the corresponding analytic decay",
              "evaluation": decay.EVALUATION, "tolerance_mv": TOLERANCE,
              "stop": "End after the explicitly selected observations have run"}
    root = "decay-comparison-" + digest(encode(policy))[:20]
    protocol = append_record(directory, make_record(root, "protocol", root, {}, policy))
    return append_record(directory, make_record("decay-batch", "run_spec", root, {"protocol": protocol}, {
        "method": METHOD, "source": source(decay), "environment": environment(), "items": design(),
    }))


def frozen_design(directory, spec_ref, decay):
    records = read_tree(directory, [spec_ref])
    spec = records[spec_ref]
    if spec["kind"] != "run_spec":
        raise ValueError("Expected a frozen comparison RunSpec")
    content = spec["content"]
    policy = records[spec["refs"]["protocol"]]["content"]
    if (content["method"] != METHOD or content["source"] != source(decay) or content["items"] != design()
            or policy["evaluation"] != decay.EVALUATION or policy["tolerance_mv"] != TOLERANCE):
        raise ValueError("Frozen comparison does not match the installed method and rule")
    return spec, policy


def probe(directory, spec_ref, selection):
    decay = evaluation_module()
    spec, policy = frozen_design(directory, spec_ref, decay)
    if spec["content"]["environment"] != environment():
        raise ValueError("Frozen comparison environment does not match the executing environment")
    items = {item["id"]: item for item in spec["content"]["items"]}
    selected = set(selection)
    if not selected or len(selected) != len(selection) or not selected <= items.keys():
        raise ValueError("Select unique observations from the frozen plan")
    import jax

    run_id = uuid4().hex
    identity = {"execution_id": run_id, "backend": "local-cpu", "execution_scope": socket.gethostname(),
                "selected": [item for item in items if item in selected], "process_id": os.getpid(), "started_at": now()}
    run_record_id = "decay-run-" + run_id
    start_ref = append_record(directory, make_record(run_record_id, "run", spec["root"], {"spec": spec_ref},
                                                     {**identity, "status": "RUNNING"}))
    outcomes = {item: {"status": "NOT_EXECUTED"} for item in items}
    started = perf_counter()
    with jax.default_device(jax.devices("cpu")[0]):
        for item in identity["selected"]:
            try:
                observation = decay.simulate(**items[item]["parameters"])
            except KeyboardInterrupt:
                outcomes[item] = {"status": "CANCELLED"}
                break
            except (ArithmeticError, ValueError, RuntimeError) as error:
                outcomes[item] = {"status": "FAILED", "reason": str(error)}
            else:
                outcomes[item] = {"status": "SUCCEEDED", "observation": observation}
    elapsed = perf_counter() - started
    states = {outcomes[item]["status"] for item in selected}
    status = ("CANCELLED" if "CANCELLED" in states else "SUCCEEDED" if states == {"SUCCEEDED"}
              else "FAILED" if states == {"FAILED"} else "PARTIAL")
    run_ref = append_record(directory, make_record(run_record_id, "run", spec["root"],
                            {"spec": spec_ref, "started": start_ref},
                            {**identity, "status": status, "outcomes": outcomes, "recorded_at": now(),
                             "actual_usage": {"wall_seconds": elapsed}}))
    assessments = []
    for item, outcome in outcomes.items():
        if outcome["status"] == "SUCCEEDED":
            result = decay.evaluate(outcome["observation"], **items[item]["parameters"],
                                    tolerance_mv=policy["tolerance_mv"])
            assessments.append(append_record(directory, make_record("eval-" + item, "assessment", spec["root"],
                              {"protocol": spec["refs"]["protocol"], "run": run_ref}, {"item": item, **result})))
    return {"start_ref": start_ref, "run_ref": run_ref, "assessment_refs": assessments}


def decision(directory, spec_ref, candidate, action, reason, *, expected=None, evidence=None, supersedes=None):
    spec = read_tree(directory, [spec_ref])[spec_ref]
    if (spec["kind"] != "run_spec" or candidate not in {item["candidate"] for item in spec["content"]["items"]}
            or action not in ACTIONS or not reason.strip()):
        raise ValueError("A frozen candidate, action and substantive reason are required")
    refs = {"subject": spec_ref, "protocol": spec["refs"]["protocol"]}
    if evidence:
        refs["evidence"] = evidence
    if supersedes:
        refs["supersedes"] = supersedes
    content = {"candidate": candidate, "action": action, "reason": reason, "recorded_at": now()}
    if expected is not None:
        if not expected.strip():
            raise ValueError("Expected evidence must be substantive")
        content["expected"] = expected
    return append_record(directory, make_record("decision-" + candidate, "proposal", spec["root"], refs, content))


def check(directory, spec_ref, evidence_refs):
    decay = evaluation_module()
    spec, policy = frozen_design(directory, spec_ref, decay)
    records = read_tree(directory, [spec_ref, *evidence_refs])
    item_map = {item["id"]: item for item in spec["content"]["items"]}
    for record in records.values():
        if record["kind"] != "run" or record["refs"]["spec"] != spec_ref:
            continue
        run = record["content"]
        selected = run["selected"]
        if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) or not set(selected) <= item_map.keys():
            raise ValueError("Run contains invalid frozen observation IDs")
        if run["status"] == "RUNNING":
            continue
        outcomes = run["outcomes"]
        start_ref = record["refs"]["started"]
        if selected != records[start_ref]["content"]["selected"] or outcomes.keys() != item_map.keys():
            raise ValueError("Terminal Run disagrees with its frozen selection or expected observations")
        for item, outcome in outcomes.items():
            status = outcome.get("status")
            if (status not in ("SUCCEEDED", "FAILED", "CANCELLED", "NOT_EXECUTED")
                    or item not in selected and status != "NOT_EXECUTED"
                    or (status == "SUCCEEDED") != ("observation" in outcome)):
                raise ValueError(f"Invalid terminal outcome for {item}")
    for record in records.values():
        if record["kind"] != "assessment":
            continue
        run = records[record["refs"]["run"]]
        if run["refs"]["spec"] != spec_ref:
            continue
        item = record["content"]["item"]
        outcome = run["content"]["outcomes"][item]
        if outcome["status"] != "SUCCEEDED":
            raise ValueError("An assessment requires a successful observation")
        measured = decay.evaluate(outcome["observation"], **item_map[item]["parameters"],
                                  tolerance_mv=policy["tolerance_mv"])
        if record["content"] != {"item": item, **measured}:
            raise ValueError("Frozen assessment differs from recomputation")
    return frontier(records, spec_ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    run = commands.add_parser("probe")
    run.add_argument("spec")
    run.add_argument("--item", action="append", required=True)
    view = commands.add_parser("frontier")
    view.add_argument("spec")
    view.add_argument("--ref", action="append", default=[])
    view.add_argument("--markdown", action="store_true")
    choose = commands.add_parser("decision")
    choose.add_argument("spec")
    choose.add_argument("candidate")
    choose.add_argument("choice", choices=ACTIONS)
    choose.add_argument("--reason", required=True)
    choose.add_argument("--expected", help="What evidence would change the recorded decision")
    choose.add_argument("--evidence")
    choose.add_argument("--supersedes")
    args = parser.parse_args()
    records = args.workspace / "research"
    if args.action == "prepare":
        print(prepare(records))
    elif args.action == "probe":
        print(json.dumps(probe(records, args.spec, args.item), indent=2))
    elif args.action == "decision":
        print(decision(records, args.spec, args.candidate, args.choice, args.reason,
                       expected=args.expected, evidence=args.evidence, supersedes=args.supersedes))
    else:
        report = check(records, args.spec, args.ref)
        print(markdown(report) if args.markdown else json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
