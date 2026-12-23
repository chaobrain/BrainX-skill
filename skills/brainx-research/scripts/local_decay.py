"""Produce or recheck the file-first CPU demonstration."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

sys.dont_write_bytecode = True

from tree import append_record, digest, encode, make_record, read_tree

METHOD_SCRIPT = Path(__file__).resolve().parents[2] / "brainx-evaluate" / "scripts"
PARAMETERS = {"initial_mv": 20.0, "tau_ms": 10.0, "dt_ms": 0.1, "steps": 12}


def evaluation_module():
    # Native installers put both Skills in the same skills directory.
    sys.path.insert(0, str(METHOD_SCRIPT))
    import decay

    return decay


def implementation(decay):
    return {Path(module).name: digest(Path(module).read_bytes())
            for module in (__file__, Path(__file__).with_name("tree.py"), decay.__file__)}


def prepare_demo(directory, tolerance, *, formal_author=None):
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive")
    decay = evaluation_module()
    records = directory / "research"
    policy = {
        "scope": "Synthetic CPU reference fixture",
        "rule": decay.EVALUATION,
        "tolerance_mv": tolerance,
        "review_required": False,
    }
    if formal_author is not None:
        policy.update(author=formal_author, review_required=True,
                      review_phases=["pre", "post"], acceptance="absolute-tolerance/v1")
    root = "local-decay-" + digest(encode(policy))[:24]

    def add(record_id, kind, refs, content):
        return append_record(records, make_record(record_id, kind, root, refs, content))

    protocol = add(root, "protocol", {}, policy)
    return add("decay-spec", "run_spec", {"protocol": protocol}, {
        "method": decay.METHOD,
        "source": implementation(decay),
        "parameters": PARAMETERS,
        "environment": {
            "python": sys.version.split()[0],
            **{name: version(name) for name in ("brainstate", "brainunit", "jax", "jaxlib")},
            "backend": "cpu",
        },
    })


def run_demo(directory, tolerance):
    return execute_demo(directory, prepare_demo(directory, tolerance))


def execute_demo(directory, spec_ref):
    import jax

    records = directory / "research"
    frozen = read_tree(records, [spec_ref])
    spec = frozen[spec_ref]
    protocol = spec["refs"]["protocol"]
    policy = frozen[protocol]["content"]
    decay = evaluation_module()
    if (spec["kind"] != "run_spec" or spec["content"]["source"] != implementation(decay)
            or spec["content"]["method"] != decay.METHOD
            or spec["content"]["parameters"] != PARAMETERS or policy["rule"] != decay.EVALUATION):
        raise ValueError("Unsupported frozen reference method or parameters")

    def add(record_id, kind, refs, content):
        return append_record(records, make_record(record_id, kind, spec["root"], refs, content))

    run_id = uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    with jax.default_device(jax.devices("cpu")[0]):
        observation = decay.simulate(**PARAMETERS)
    elapsed = perf_counter() - start
    run = add("run-" + run_id, "run", {"spec": spec_ref}, {
        "execution_id": run_id,
        "backend": "local-cpu",
        "execution_scope": "brainx-local-decay",
        "process_id": os.getpid(),
        "started_at": started_at,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "actual_usage": {"wall_seconds": elapsed},
        "status": "SUCCEEDED",
        "observation": observation,
    })
    evaluation = decay.evaluate(observation, **PARAMETERS, tolerance_mv=policy["tolerance_mv"])
    assessment = add("assessment-" + run_id, "assessment", {"run": run, "protocol": protocol}, evaluation)
    return add("conclusion-" + run_id, "conclusion", {"assessment": assessment, "protocol": protocol}, {
        "claim": "Linear voltage decay compared with the analytic reference",
        "stop": "FIXTURE_COMPLETED",
    })


def qualification(directory, conclusion_ref):
    result = {
        "version": 1, "conclusion_ref": conclusion_ref, "status": "UNVERIFIED",
        "evaluation": "UNKNOWN", "execution": "UNKNOWN", "verified_facts": [],
        "missing": [], "limitations": ["Synthetic fixture and locally writable execution records"],
    }
    try:
        records = read_tree(directory / "research", [conclusion_ref])
        conclusion = records[conclusion_ref]
        if conclusion["kind"] != "conclusion":
            raise ValueError("Expected a conclusion reference")
        result.update(protocol_ref=conclusion["refs"]["protocol"],
                      assessment_ref=conclusion["refs"]["assessment"])
        protocol = records[result["protocol_ref"]]["content"]
        assessment = records[result["assessment_ref"]]
        run = records[assessment["refs"]["run"]]
        spec = records[run["refs"]["spec"]]["content"]
        result["verified_facts"].append("Readable immutable records and matching protocol references")
        result["run_ref"] = assessment["refs"]["run"]
        if run["content"].get("status") == "SUCCEEDED":
            result["execution"] = "REPORTED_SUCCEEDED"
        decay = evaluation_module()
        result["method"] = decay.EVALUATION
        if (protocol.get("rule") != decay.EVALUATION or spec.get("method") != decay.METHOD
                or spec.get("source") != implementation(decay)):
            raise ValueError("Frozen model or evaluation method differs from the installed implementation")
        evaluation = decay.evaluate(run["content"]["observation"], **spec["parameters"],
                                    tolerance_mv=protocol["tolerance_mv"])
        if evaluation != assessment["content"]:
            raise ValueError("Recorded assessment differs from recomputation")
        result["evaluation"] = evaluation["result"]
        result["verified_facts"].append("Recomputed the numerical assessment on the recorded trajectory")
        if protocol.get("review_required") is not False:
            result["missing"].append("Applicable independent review receipt")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result["missing"].append(str(error))
    result["missing"].append("Independently verifiable execution provenance and formal research authorization")
    return result


def markdown(result):
    references = [f"- {name}: `{result[name]}`" for name in
                  ("conclusion_ref", "protocol_ref", "assessment_ref", "run_ref", "method") if name in result]
    details = [f"- {item}" for group in ("verified_facts", "missing", "limitations") for item in result[group]]
    return "\n".join([
        "# BrainX CPU reference check", "",
        f"Research qualification **{result['status']}**",
        f"Numerical evaluation **{result['evaluation']}**",
        f"Execution evidence **{result['execution']}**",
        "", *references, "", *details, "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    operations = parser.add_subparsers(dest="operation", required=True)
    run = operations.add_parser("run")
    run.add_argument("--tolerance-mv", type=float, default=1e-4)
    check = operations.add_parser("check")
    check.add_argument("conclusion_ref")
    parser.add_argument("--markdown", action="store_true", help="Emit a report for Studio's Markdown importer")
    args = parser.parse_args()
    if args.operation == "run":
        if not math.isfinite(args.tolerance_mv) or args.tolerance_mv <= 0:
            parser.error("--tolerance-mv must be finite and positive")
        ref = run_demo(args.directory, args.tolerance_mv)
    else:
        ref = args.conclusion_ref
    result = qualification(args.directory, ref)
    print(markdown(result) if args.markdown else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
