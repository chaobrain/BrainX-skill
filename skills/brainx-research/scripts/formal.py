"""Check the P3 independently attested linear-decay research contract."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from local_decay import execute_demo, prepare_demo, qualification
from tree import append_record, digest, encode, make_record, read_tree

REVIEW_SCRIPTS = Path(__file__).resolve().parents[2] / "brainx-review" / "scripts"
sys.path.insert(0, str(REVIEW_SCRIPTS))
from review import PRINCIPAL, check_review, signed_receipt, trusted_actors

METHOD = "brainx-formal-linear-decay/v1"
CLAIM = "Linear voltage decay compared with the analytic reference"


def moment(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("Receipt chronology requires timezone-aware timestamps")
    return timestamp


def authorization_payload(directory, trust, spec_ref, expires_at):
    actors = trust["actors"]
    records = read_tree(directory / "research", [spec_ref])
    spec = records[spec_ref]
    if spec["kind"] != "run_spec":
        raise ValueError("Expected a RunSpec")
    protocol_ref = spec["refs"]["protocol"]
    policy = records[protocol_ref]["content"]
    author = policy.get("author")
    if (not isinstance(author, str) or not PRINCIPAL.fullmatch(author)
            or author in (actors["reviewer"]["principal"], actors["backend"]["principal"])
            or policy.get("review_required") is not True or policy.get("review_phases") != ["pre", "post"]
            or policy.get("acceptance") != "absolute-tolerance/v1"):
        raise ValueError("The frozen protocol does not establish the required review and acceptance policy")
    if moment(expires_at) <= datetime.now().astimezone():
        raise ValueError("The frozen research authorization has expired")
    return {"version": 1, "protocol_ref": protocol_ref, "spec_ref": spec_ref, "author": author,
            "authorized": True, "expires_at": expires_at, "reviewer": actors["reviewer"]["principal"],
            "independent_reviewer": True}


def authorized_pre(directory, trust, spec_ref, pre_ref):
    actors = trust["actors"]
    receipts = directory / "receipts"
    authorization = signed_receipt(receipts, "authorization-" + spec_ref, actors["authority"])
    expected = authorization_payload(directory, trust, spec_ref, authorization.get("expires_at"))
    if (authorization != expected or authorization["authorized"] is not True
            or authorization["independent_reviewer"] is not True):
        raise ValueError("Authorization does not cover the exact protocol, RunSpec and author")
    records = read_tree(directory / "research", [pre_ref])
    return check_review(records, pre_ref, signed_receipt(receipts, "review-" + pre_ref, actors["reviewer"]),
                        directory=receipts, phase="pre", protocol=expected["protocol_ref"], subject=spec_ref,
                        author=expected["author"],
                        reviewer=actors["reviewer"]["principal"])


def backend_payload(run_ref, run, pre_ref, pre):
    content = run["content"]
    started, finished = content["started_at"], content["recorded_at"]
    if (run["kind"] != "run" or content["status"] != "SUCCEEDED"
            or not moment(pre["decided_at"]) <= moment(started) <= moment(finished) <= datetime.now().astimezone()):
        raise ValueError("The run is incomplete or its chronology disagrees with the pre-review")
    return {"version": 1, "run_ref": run_ref, "spec_ref": run["refs"]["spec"], "pre_review_ref": pre_ref,
            "terminal": content["status"], "started_at": started, "finished_at": finished}


def save_receipt_content(directory, name, raw):
    target = directory / "receipts" / (name + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as file:
            file.write(raw)
    except FileExistsError:
        with target.open("rb") as file:
            if file.read(len(raw) + 1) != raw:
                raise ValueError(f"The existing receipt was preserved because its bytes differ: {target}") from None
    return target


def save_unsigned_packet(directory, name, payload):
    return save_receipt_content(directory, name, encode(payload))


def freeze_review(directory, trust, phase, subject_ref, *, verdict, decided_at, raw_path, findings):
    records_dir = directory / "research"
    records = read_tree(records_dir, [subject_ref])
    subject = records[subject_ref]
    expected_kind = {"pre": "run_spec", "post": "assessment"}.get(phase)
    if subject["kind"] != expected_kind or verdict not in ("PASS", "REFUSE", "BLOCKED"):
        raise ValueError("The review stage, exact subject or verdict is invalid")
    protocol_ref = subject["refs"]["protocol"]
    reviewer = trust["actors"]["reviewer"]["principal"]
    if reviewer == records[protocol_ref]["content"].get("author"):
        raise ValueError("The reviewer must be independent of the author")
    decided = moment(decided_at)
    if not findings.strip() or decided > datetime.now().astimezone():
        raise ValueError("Provide review findings and the actual decision timestamp")
    evidence_refs = [subject_ref]
    if phase == "post":
        run_ref = subject["refs"]["run"]
        if decided < moment(records[run_ref]["content"]["recorded_at"]):
            raise ValueError("The post-review decision predates the recorded terminal state")
        evidence_refs.append(run_ref)
    with raw_path.open("rb") as file:
        raw = file.read(256 * 1024 + 1)
    if not raw or len(raw) > 256 * 1024:
        raise ValueError("The raw review receipt is empty or exceeds 256 KiB")
    raw_ref = digest(raw)
    save_receipt_content(directory, "native-" + raw_ref, raw)
    return append_record(records_dir, make_record("review-" + phase, "review", subject["root"],
                         {"protocol": protocol_ref, "subject": subject_ref},
                         {"phase": phase, "reviewer": reviewer, "evidence_refs": evidence_refs,
                          "access": "read-only", "verdict": verdict, "decided_at": decided_at,
                          "findings": findings, "native_receipt_sha256": raw_ref}))


def prepare_packet(directory, trust, role, ref, *, expires_at=None, pre_ref=None):
    if role == "authority":
        if expires_at is None or pre_ref is not None:
            raise ValueError("Authority packets require --expires-at and a RunSpec reference")
        return save_unsigned_packet(directory, "authorization-" + ref,
                                    authorization_payload(directory, trust, ref, expires_at))
    records = read_tree(directory / "research", [ref])
    record = records[ref]
    if role == "backend":
        if record["kind"] != "run" or pre_ref is None or expires_at is not None:
            raise ValueError("Backend packets require a Run reference and --pre-review")
        pre = authorized_pre(directory, trust, record["refs"]["spec"], pre_ref)
        if pre["verdict"] != "PASS":
            raise ValueError("The backend packet requires an accepted pre-review")
        return save_unsigned_packet(directory, "backend-" + ref, backend_payload(ref, record, pre_ref, pre))
    if role != "reviewer" or record["kind"] != "review" or expires_at is not None or pre_ref is not None:
        raise ValueError("Reviewer packets require a frozen Review reference")
    protocol = record["refs"]["protocol"]
    phase = record["content"]["phase"]
    if phase not in ("pre", "post"):
        raise ValueError("The reviewer packet requires a pre or post review")
    payload = {"version": 1, "review_ref": ref}
    check_review(records, ref, payload, directory=directory / "receipts", phase=phase, protocol=protocol,
                 subject=record["refs"]["subject"], author=records[protocol]["content"]["author"],
                 reviewer=trust["actors"]["reviewer"]["principal"])
    return save_unsigned_packet(directory, "review-" + ref, payload)


def formal_check(directory, conclusion_ref, pre_ref, post_ref, trust_path):
    numerical = qualification(directory, conclusion_ref)
    result = {
        **numerical, "version": 2, "check_method": METHOD, "criterion": "INCONCLUSIVE",
        "review_refs": {"pre": pre_ref, "post": post_ref}, "reviews": {"pre": "UNKNOWN", "post": "UNKNOWN"},
        "missing": [], "limitations": ["Limited to the frozen linear voltage decay reference"],
    }
    trust = None
    try:
        trust = trusted_actors(trust_path, directory)
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["missing"].append(str(error))
    if trust is not None:
        result["trust_environment"] = trust["environment"]
        result["trust_policy_sha256"] = digest(encode(trust))
    result["execution"] = "UNKNOWN"
    try:
        records = read_tree(directory / "research", [conclusion_ref, pre_ref, post_ref])
        conclusion = records[conclusion_ref]
        if conclusion["content"] != {"claim": CLAIM, "stop": "FIXTURE_COMPLETED"}:
            raise ValueError("Conclusion claim or stop differs from the supported reference method")
        protocol_ref, assessment_ref = conclusion["refs"]["protocol"], conclusion["refs"]["assessment"]
        assessment = records[assessment_ref]
        run_ref = assessment["refs"]["run"]
        run = records[run_ref]
        spec_ref = run["refs"]["spec"]
        result["spec_ref"] = spec_ref
        for review_ref, phase, subject in ((pre_ref, "pre", spec_ref), (post_ref, "post", assessment_ref)):
            record = records[review_ref]
            if record["kind"] != "review" or record["refs"] != {"protocol": protocol_ref, "subject": subject}:
                raise ValueError(f"{phase} review is for a different frozen subject or protocol")
        if trust is None:
            return result
        actors = trust["actors"]
        receipts = directory / "receipts"
        pre = authorized_pre(directory, trust, spec_ref, pre_ref)
        result["reviews"]["pre"] = pre["verdict"]
        if pre["verdict"] != "PASS":
            raise ValueError("Pre-run review did not accept the frozen RunSpec")
        expected = backend_payload(run_ref, run, pre_ref, pre)
        if signed_receipt(receipts, "backend-" + run_ref, actors["backend"]) != expected:
            raise ValueError("Backend receipt does not bind the successful frozen run and pre-review")
        finished = moment(expected["finished_at"])
        result["execution"] = "ATTESTED_SUCCEEDED"
        result["verified_facts"].append("Trusted backend attested the frozen run, terminal state and pre-review")
        post = check_review(records, post_ref, signed_receipt(receipts, "review-" + post_ref, actors["reviewer"]),
                            directory=receipts, phase="post", protocol=protocol_ref, subject=assessment_ref,
                            author=records[protocol_ref]["content"]["author"], reviewer=actors["reviewer"]["principal"])
        if not finished <= moment(post["decided_at"]) <= datetime.now().astimezone():
            raise ValueError("Post-run review time disagrees with the backend terminal state")
        result["reviews"]["post"] = post["verdict"]
        if post["verdict"] != "PASS":
            raise ValueError("Post-run review did not accept the frozen assessment")
        result["verified_facts"].append("Trusted authorization and scoped pre-run and post-run review receipts verified")
        if result["evaluation"] not in ("PASS", "FAIL"):
            result["missing"].extend(numerical["missing"])
            raise ValueError("No conclusive matching recomputation")
        result["criterion"] = "MET" if result["evaluation"] == "PASS" else "NOT_MET"
        result["status"] = "QUALIFIED" if trust["environment"] == "deployment" else "FIXTURE_VERIFIED"
        if trust["environment"] == "fixture":
            result["limitations"].append("Fixture trust policy. No authorized deployment identity was established.")
    except (OSError, ValueError, TypeError, KeyError, OverflowError, subprocess.TimeoutExpired) as error:
        result["missing"].append(str(error))
    return result


def markdown(result):
    lines = [
        "# BrainX P3 qualification check", "",
        f"Research qualification **{result['status']}**", "",
        f"Numerical evaluation **{result['evaluation']}**", "",
        f"Criterion **{result['criterion']}**", "",
        f"Execution **{result['execution']}**", "",
        f"Pre-run review **{result['reviews']['pre']}**", "",
        f"Post-run review **{result['reviews']['post']}**", "",
    ]
    for field in ("conclusion_ref", "protocol_ref", "spec_ref", "run_ref", "assessment_ref", "trust_policy_sha256"):
        value = result.get(field)
        if value and all(character in "abcdefghijklmnopqrstuvwxyz0123456789-_@" for character in value):
            lines.append(f"- {field} `{value}`")
    for label, field in (("Verified facts", "verified_facts"), ("Missing evidence", "missing"), ("Limitations", "limitations")):
        if result[field]:
            lines.extend(("", "## " + label, "", *("- " + " ".join(item.splitlines()) for item in result[field])))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    commands = parser.add_subparsers(dest="operation", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("author")
    prepare.add_argument("--tolerance-mv", type=float, default=1e-4)
    run = commands.add_parser("run")
    run.add_argument("spec")
    run.add_argument("pre_review")
    run.add_argument("--trust", type=Path, required=True)
    packet = commands.add_parser("packet", help="Write an unsigned receipt for an operator-managed signer")
    packet.add_argument("role", choices=["authority", "reviewer", "backend"])
    packet.add_argument("reference")
    packet.add_argument("--trust", type=Path, required=True)
    packet.add_argument("--expires-at")
    packet.add_argument("--pre-review")
    stamp = commands.add_parser("freeze-review", help="Archive a supplied review and raw receipt before signing")
    stamp.add_argument("phase", choices=["pre", "post"])
    stamp.add_argument("subject")
    stamp.add_argument("--trust", type=Path, required=True)
    stamp.add_argument("--raw-receipt", type=Path, required=True)
    stamp.add_argument("--findings", required=True)
    stamp.add_argument("--verdict", choices=["PASS", "REFUSE", "BLOCKED"], required=True)
    stamp.add_argument("--decided-at", required=True)
    stamp.add_argument("--read-only", required=True, action="store_true",
                       help="Confirm that the review was performed with read-only access")
    check = commands.add_parser("check")
    check.add_argument("conclusion")
    check.add_argument("pre_review")
    check.add_argument("post_review")
    check.add_argument("--trust", type=Path, required=True)
    check.add_argument("--markdown", action="store_true")
    check.add_argument("--require-qualified", action="store_true", help="Exit nonzero unless deployment is QUALIFIED")
    args = parser.parse_args()
    if args.operation == "prepare":
        if not PRINCIPAL.fullmatch(args.author):
            parser.error("Invalid author principal")
        print(prepare_demo(args.workspace, args.tolerance_mv, formal_author=args.author))
    elif args.operation == "run":
        pre = authorized_pre(args.workspace, trusted_actors(args.trust, args.workspace), args.spec, args.pre_review)
        if pre["verdict"] != "PASS" or moment(pre["decided_at"]) > datetime.now().astimezone():
            parser.error("The exact frozen RunSpec requires a timely accepted pre-review")
        print(execute_demo(args.workspace, args.spec))
    elif args.operation == "packet":
        try:
            target = prepare_packet(args.workspace, trusted_actors(args.trust, args.workspace), args.role,
                                    args.reference, expires_at=args.expires_at, pre_ref=args.pre_review)
        except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
            parser.error(str(error))
        print(target)
    elif args.operation == "freeze-review":
        try:
            ref = freeze_review(args.workspace, trusted_actors(args.trust, args.workspace), args.phase, args.subject,
                                verdict=args.verdict, decided_at=args.decided_at, raw_path=args.raw_receipt,
                                findings=args.findings)
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        print(ref)
    else:
        report = formal_check(args.workspace, args.conclusion, args.pre_review, args.post_review, args.trust)
        print(markdown(report) if args.markdown else json.dumps(report, indent=2))
        if args.require_qualified and report["status"] != "QUALIFIED":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
