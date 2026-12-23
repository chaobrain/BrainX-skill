"""Summarize coverage while retaining each frozen execution in a frontier."""

import argparse
import json
from pathlib import Path

from frontier import decision_lines


def coverage(report):
    rows = []
    for row in report["items"]:
        executions = row["executions"]
        attempted = {execution["status"] for execution in executions if execution["status"] != "NOT_EXECUTED"}
        if not attempted:
            status = "NOT_EXECUTED" if executions else "UNKNOWN"
        else:
            status = next(iter(attempted)) if len(attempted) == 1 else "UNKNOWN"
        rows.append({**row, "status": status})
    return {**report, "items": rows, "coverage": {
        "expected": len(rows),
        "observed": sum(any(run["status"] == "SUCCEEDED" for run in row["executions"]) for row in rows),
    }}


def markdown(report):
    count = report["coverage"]
    lines = ["# BrainX finite CPU comparison", "",
             f"Coverage: {count['observed']} of {count['expected']} items observed", "",
             "## Candidate observations", ""]
    for row in report["items"]:
        history = ", ".join(f"{run['status']} / {run['evaluation']}" for run in row["executions"])
        detail = f" ({history})" if history else ""
        lines.append(f"- {row['candidate']} / seed {row['seed']}: {row['status']}{detail}")
    lines.extend(("", "## Recorded decisions", ""))
    lines.extend(decision_lines(report["candidates"]))
    lines.extend(("", "## Recorded usage", "",
                  f"- {report['budget']['confirmed_usage']:.6f} CPU wall seconds",
                  f"- Conflicts: {len(report['conflicts'])}", ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Verified frontier JSON from its frozen method")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    report = coverage(json.loads(args.report.read_bytes()))
    print(markdown(report) if args.markdown else json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
