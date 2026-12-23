"""Read the scoped frontier of a finite research plan."""

from collections import defaultdict

from tree import budget_view

ACTIONS = ("PRIORITIZE", "DEFER", "PRUNE", "REACTIVATE")


def frontier(records, spec_ref):
    spec = records[spec_ref]
    items = spec["content"]["items"]
    runs, evaluations, decisions = defaultdict(list), defaultdict(list), defaultdict(list)
    for ref, record in records.items():
        refs, content = record["refs"], record["content"]
        if record["kind"] == "run" and refs["spec"] == spec_ref:
            runs[refs.get("started", ref)].append(ref)
        elif record["kind"] == "assessment" and refs["run"] in records:
            run = records[refs["run"]]
            if run["refs"]["spec"] == spec_ref:
                evaluations[(refs["run"], content.get("item"))].append(ref)
        elif record["kind"] == "proposal" and refs["subject"] == spec_ref:
            decisions[content.get("candidate")].append(ref)

    rows = [{"item": item["id"], "candidate": item["candidate"], "seed": item["seed"], "executions": []}
            for item in items]
    conflicts, metered = [], {}
    for started_ref, versions in sorted(runs.items()):
        terminal = sorted(set(versions) - {started_ref})
        if len(terminal) > 1:
            conflicts.append({"kind": "run", "start_ref": started_ref, "refs": terminal})
        run_ref = terminal[0] if len(terminal) == 1 else started_ref
        run = records[run_ref]["content"]
        metered[run_ref] = records[run_ref]
        selected = run["selected"]
        outcomes = run.get("outcomes", {})
        for row in rows:
            item_id = row["item"]
            if len(terminal) > 1:
                status = "UNKNOWN" if item_id in selected else "NOT_EXECUTED"
            else:
                default = "UNKNOWN" if item_id in selected else "NOT_EXECUTED"
                status = outcomes.get(item_id, {}).get("status", default)
            refs = sorted(evaluations[(run_ref, item_id)]) if status == "SUCCEEDED" else []
            values = {records[ref]["content"]["result"] for ref in refs}
            if len(values) > 1:
                conflicts.append({"kind": "assessment", "item": item_id, "refs": refs})
            result = next(iter(values)) if len(values) == 1 else "UNKNOWN"
            row["executions"].append({"run_ref": run_ref, "status": status, "evaluation": result,
                                      "assessment_refs": refs})

    candidates = {}
    for candidate in sorted({item["candidate"] for item in items}):
        refs = decisions[candidate]
        ancestors = {records[ref]["refs"].get("supersedes") for ref in refs}
        tips = sorted(set(refs) - ancestors)
        values = {records[ref]["content"]["action"] for ref in tips}
        if len(values) > 1:
            conflicts.append({"kind": "decision", "candidate": candidate, "refs": tips})
        status = ("CONFLICT" if len(values) > 1 else next(iter(values)) if values else "UNRECORDED")
        history = []
        for ref in sorted(set(refs)):
            record = records[ref]
            content, links = record["content"], record["refs"]
            evidence_ref = links.get("evidence")
            evidence = None
            if evidence_ref:
                assessment = records[evidence_ref]
                evidence = {"assessment_ref": evidence_ref, "run_ref": assessment["refs"]["run"],
                            "item": assessment["content"]["item"], "result": assessment["content"]["result"]}
            history.append({"ref": ref, "action": content["action"], "reason": content.get("reason"),
                            "expected": content.get("expected"), "evidence": evidence,
                            "supersedes": links.get("supersedes")})
        candidates[candidate] = {"action": status, "decision_refs": tips, "decision_history": history}

    for row in rows:
        statuses = {item["status"] for item in row["executions"]}
        row["status"] = next(iter(statuses)) if len(statuses) == 1 else "UNKNOWN"
    budget = budget_view(metered, spec["root"], "wall_seconds",
                         approved=None, in_flight=None, reserve=None)
    if conflicts:
        budget["remaining_estimate"] = None
    return {"spec_ref": spec_ref, "items": rows, "candidates": candidates,
            "conflicts": conflicts, "budget": budget}


def markdown(report):
    lines = ["# BrainX finite CPU comparison", "", "## Observations", ""]
    for row in report["items"]:
        runs = row["executions"]
        evidence = ", ".join(f"{run['status']} / {run['evaluation']}" for run in runs)
        lines.append(f"- {row['candidate']} / seed {row['seed']}: {evidence or row['status']}")
    lines.extend(["", "## Decisions", ""])
    lines.extend(decision_lines(report["candidates"]))
    lines.extend(["", "## Recorded usage", "",
                  f"- {report['budget']['confirmed_usage']:.6f} CPU wall seconds",
                  f"- Unresolved execution records: {len(report['budget']['unknown_records'])}",
                  f"- Conflicts: {len(report['conflicts'])}", ""])
    return "\n".join(lines)


def decision_lines(candidates):
    lines = []
    for candidate, state in candidates.items():
        lines.append(f"- {candidate}: {state['action']}")
        for decision in state.get("decision_history", []):
            lines.append(f"  - {decision['action']} ({decision['ref']})")
            if decision["reason"]:
                lines.append(f"    - Reason: {' '.join(decision['reason'].splitlines())}")
            if decision["expected"]:
                lines.append(f"    - Expected evidence: {' '.join(decision['expected'].splitlines())}")
            if decision["supersedes"]:
                lines.append(f"    - Revises: {decision['supersedes']}")
            if evidence := decision["evidence"]:
                lines.append(f"    - Observed {evidence['item']}: {evidence['result']} "
                             f"({evidence['assessment_ref']}, Run {evidence['run_ref']})")
    return lines
