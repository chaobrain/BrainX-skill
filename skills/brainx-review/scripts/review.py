"""Verify actor receipts with OpenSSH and check the frozen review scope."""

import json
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

ROLES = ("authority", "backend", "reviewer")
NAMESPACE = "brainx-research-v1"
PRINCIPAL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]{0,127}")
PUBLIC_KEY = re.compile(r"(?:ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa) [A-Za-z0-9+/]+={0,2}")


def trusted_actors(path, workspace):
    path = Path(path).resolve(strict=True)
    if path.is_relative_to(Path(workspace).resolve()):
        raise ValueError("Select an operator-managed trust policy outside the research workspace")
    policy = json.loads(path.read_bytes())
    if (not isinstance(policy, dict) or type(policy.get("version")) is not int or policy["version"] != 1
            or policy.get("environment") not in ("fixture", "deployment")
            or not isinstance(policy.get("actors"), dict) or set(policy["actors"]) != set(ROLES)):
        raise ValueError("Unsupported trust policy")
    principals, keys = set(), set()
    for role in ROLES:
        actor = policy["actors"][role]
        if (not isinstance(actor, dict) or set(actor) != {"principal", "public_key"}
                or not isinstance(actor["principal"], str) or not PRINCIPAL.fullmatch(actor["principal"])
                or not isinstance(actor["public_key"], str) or not PUBLIC_KEY.fullmatch(actor["public_key"])):
            raise ValueError(f"Invalid trust principal or key for {role}")
        principals.add(actor["principal"])
        keys.add(actor["public_key"].split()[1])
    if len(principals) != len(ROLES) or len(keys) != len(ROLES):
        raise ValueError("Authority, backend and reviewer must have separate principals and keys")
    return policy


def signed_receipt(directory, name, actor):
    """Return the exact verified payload. The expected signer is supplied by the operator."""
    directory = Path(directory)
    with (directory / (name + ".json")).open("rb") as file:
        raw = file.read(64 * 1024 + 1)
    with (directory / (name + ".json.sig")).open("rb") as file:
        signature = file.read(16 * 1024 + 1)
    if len(raw) > 64 * 1024 or len(signature) > 16 * 1024:
        raise ValueError(f"Oversized {name} receipt")
    with tempfile.TemporaryDirectory(prefix="brainx-receipt-") as temporary:
        temp = Path(temporary)
        allowed = temp / "allowed"
        allowed.write_text(actor["principal"] + " " + actor["public_key"] + "\n", encoding="ascii")
        frozen_signature = temp / "signature"
        frozen_signature.write_bytes(signature)
        process = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I", actor["principal"],
                                  "-n", NAMESPACE, "-s", str(frozen_signature)],
                                 input=raw, capture_output=True, timeout=10, check=False)
    if process.returncode:
        raise ValueError(f"{name} signature could not be verified against the trusted principal")
    value = json.loads(raw)
    if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError(f"Invalid {name} receipt")
    return value


def check_review(records, review_ref, receipt, *, directory, phase, protocol, subject, author, reviewer):
    record = records[review_ref]
    content = record["content"]
    if record["kind"] != "review" or record["refs"] != {"protocol": protocol, "subject": subject}:
        raise ValueError(f"{phase} review covers a different frozen subject or protocol")
    if receipt != {"version": 1, "review_ref": review_ref}:
        raise ValueError(f"{phase} receipt is for a different review")
    kind = "run_spec" if phase == "pre" else "assessment"
    evidence = ([subject] if phase == "pre" else [subject, records[subject]["refs"]["run"]])
    if (content.get("phase") != phase or records[subject]["kind"] != kind
            or content.get("evidence_refs") != evidence
            or content.get("reviewer") != reviewer or reviewer == author
            or content.get("access") != "read-only"):
        raise ValueError(f"{phase} review is missing scoped evidence or independence")
    raw_ref = content.get("native_receipt_sha256")
    if not isinstance(raw_ref, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_ref):
        raise ValueError(f"{phase} review is missing the raw receipt reference")
    with (Path(directory) / ("native-" + raw_ref + ".json")).open("rb") as file:
        raw = file.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024 or hashlib.sha256(raw).hexdigest() != raw_ref:
        raise ValueError(f"{phase} raw review receipt differs from the frozen reference")
    if not isinstance(content.get("findings"), str) or not content["findings"].strip():
        raise ValueError(f"{phase} review has no review findings")
    if content.get("verdict") not in ("PASS", "REFUSE", "BLOCKED"):
        raise ValueError(f"Invalid {phase} review verdict")
    return content
