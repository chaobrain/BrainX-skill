"""Read and append frozen records in a locally isolated research directory."""

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

IDENTIFIER = r"[a-z][a-z0-9_-]{0,63}"
REFERENCE = re.compile(rf"({IDENTIFIER})@([0-9a-f]{{64}})")
RELATIONS = {
    "protocol": {"parent": ("protocol",)},
    "run_spec": {"protocol": ("protocol",)},
    "run": {"spec": ("run_spec",), "started": ("run",)},
    "assessment": {"run": ("run",), "protocol": ("protocol",)},
    "proposal": {"protocol": ("protocol",), "subject": ("run_spec",),
                 "supersedes": ("proposal",), "evidence": ("assessment",)},
    "review": {"protocol": ("protocol",), "subject": ("run_spec", "assessment")},
    "conclusion": {"assessment": ("assessment",), "protocol": ("protocol",)},
}
REQUIRED = {
    "protocol": set(),
    "run_spec": {"protocol"},
    "run": {"spec"},
    "assessment": {"run", "protocol"},
    "proposal": {"protocol", "subject"},
    "review": {"protocol", "subject"},
    "conclusion": {"assessment", "protocol"},
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record_path(directory, ref):
    if not isinstance(ref, str) or not REFERENCE.fullmatch(ref):
        raise ValueError(f"Invalid frozen reference: {ref!r}")
    return Path(directory) / (ref + ".json")


def make_record(record_id, kind, root, refs, content):
    return dict(version=1, id=record_id, kind=kind, root=root, refs=refs, content=content)


def validate_record(record):
    if not isinstance(record, dict) or set(record) != {"version", "id", "kind", "root", "refs", "content"}:
        raise ValueError("Unexpected record fields")
    if type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("Unsupported record version")
    for field in ("id", "root"):
        if not isinstance(record[field], str) or not re.fullmatch(IDENTIFIER, record[field]):
            raise ValueError(f"Invalid {field}")
    kind, refs = record["kind"], record["refs"]
    if not isinstance(kind, str) or kind not in RELATIONS:
        raise ValueError("Unsupported record kind")
    if not isinstance(refs, dict) or not REQUIRED[kind] <= refs.keys() <= RELATIONS[kind].keys():
        raise ValueError(f"Invalid relations for {kind}")
    if kind == "protocol" and record["id"] != record["root"]:
        raise ValueError("Protocol revisions must preserve their research identity")
    if not isinstance(record["content"], dict) or not record["content"]:
        raise ValueError("Record content must be an object with facts")


def read_tree(directory, refs):
    """Resolve only the requested frozen records and their ancestors."""
    records = {}
    pending = list(refs)
    while pending:
        ref = pending.pop()
        path = record_path(directory, ref)
        if ref in records:
            continue
        raw = path.read_bytes()
        record = json.loads(raw)
        validate_record(record)
        if raw != encode(record) or ref != f"{record['id']}@{digest(raw)}":
            raise ValueError(f"Frozen record identity does not match {ref}")
        records[ref] = record
        pending.extend(record["refs"].values())
    for record in records.values():
        validate_relations(record, records)
    return records


def validate_relations(record, records):
    for relation, ref in record["refs"].items():
        target = records[ref]
        if target["kind"] not in RELATIONS[record["kind"]][relation] or target["root"] != record["root"]:
            raise ValueError(f"Invalid {relation} for {record['id']}")
    refs = record["refs"]
    if record["kind"] == "run" and "started" in refs:
        start = records[refs["started"]]
        scope = ("execution_id", "backend", "execution_scope")
        if (start["id"] != record["id"] or start["refs"] != {"spec": refs["spec"]}
                or start["content"].get("status") != "RUNNING"
                or record["content"].get("status") not in ("SUCCEEDED", "FAILED", "CANCELLED", "PARTIAL")
                or any(not isinstance(record["content"].get(key), str)
                       or start["content"].get(key) != record["content"][key] for key in scope)):
            raise ValueError("Terminal Run does not match its frozen execution start")
    if record["kind"] == "assessment":
        if records[records[refs["run"]]["refs"]["spec"]]["refs"]["protocol"] != refs["protocol"]:
            raise ValueError("Assessment and RunSpec disagree on the frozen protocol")
    if record["kind"] == "conclusion":
        if records[refs["assessment"]]["refs"]["protocol"] != refs["protocol"]:
            raise ValueError("Conclusion and assessment disagree on the frozen protocol")
    if record["kind"] == "review":
        if records[refs["subject"]]["refs"]["protocol"] != refs["protocol"]:
            raise ValueError("Review and subject disagree on the frozen protocol")
    if record["kind"] == "proposal":
        if records[refs["subject"]]["refs"]["protocol"] != refs["protocol"]:
            raise ValueError("Proposal and subject disagree on the frozen protocol")
        if "supersedes" in refs:
            prior = records[refs["supersedes"]]
            if (prior["refs"]["subject"] != refs["subject"]
                    or prior["content"].get("candidate") != record["content"].get("candidate")):
                raise ValueError("A decision may only supersede the same frozen candidate")
        if "evidence" in refs:
            assessment = records[refs["evidence"]]
            if records[assessment["refs"]["run"]]["refs"]["spec"] != refs["subject"]:
                raise ValueError("Proposal evidence concerns a different frozen RunSpec")


def append_record(directory, record):
    """Publish one immutable record, or reuse an identical existing record."""
    validate_record(record)
    validate_relations(record, read_tree(directory, record["refs"].values()))
    raw = encode(record)
    ref = f"{record['id']}@{digest(raw)}"
    target = record_path(directory, ref)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(raw)
            temp.close()
            try:
                # Windows rename rejects existing destinations and works in writable ACP scratch.
                if os.name == "nt":
                    os.rename(temp_path, target)
                else:
                    os.link(temp_path, target)
            except FileExistsError:
                if target.read_bytes() != raw:
                    raise ValueError(f"Conflicting content at {ref}") from None
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)
    return ref


def budget_view(records, root, dimension, *, approved, in_flight, reserve, history_complete=False):
    """Summarize one resource from scoped records and separately supplied estimates."""
    for label, value in {"approved": approved, "in_flight": in_flight, "reserve": reserve}.items():
        if value is not None and not is_measurement(value):
            raise ValueError(f"{label} must be finite and nonnegative")

    measurements = {}
    unknown = []
    for ref, record in records.items():
        if record["kind"] != "run" or record["root"] != root:
            continue
        content = record["content"]
        backend, scope, run_id = (content.get(key) for key in ("backend", "execution_scope", "execution_id"))
        usage = content.get("actual_usage")
        amount = usage.get(dimension) if isinstance(usage, dict) else None
        if not all(isinstance(value, str) and value for value in (backend, scope, run_id)) or not is_measurement(amount):
            unknown.append(ref)
            continue
        measurements.setdefault((backend, scope, run_id), set()).add(amount)

    conflicts = sorted(identity for identity, values in measurements.items() if len(values) > 1)
    measured = math.fsum(next(iter(values)) for values in measurements.values() if len(values) == 1)
    remaining = None
    if history_complete and not unknown and not conflicts and None not in (approved, in_flight, reserve):
        remaining = approved - measured - in_flight - reserve
    return {
        "dimension": dimension, "confirmed_usage": measured, "in_flight_estimate": in_flight,
        "confirmation_reserve": reserve, "approved": approved, "remaining_estimate": remaining,
        "unknown_records": sorted(unknown), "conflicting_executions": conflicts,
        "history_complete": history_complete,
    }


def is_measurement(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max
