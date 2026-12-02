"""Frozen, sequential skill/no-skill pilot. No credentials are archived."""
import argparse
import hashlib
import json
import os
import re
import signal
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import sys
from capture import atomic_json, interrupted_attempts

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = "codex/gpt-6.1-sol"
IMAGE = "brainx-eval:2026.10.25-py312"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(root):
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".system" not in path.relative_to(root).parts:
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(path.read_bytes())
    return h.hexdigest()


def call(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def mount(source, target, mode="ro"):
    return ["--mount", f"type=bind,source={source},target={target},readonly" if mode == "ro"
            else f"type=bind,source={source},target={target}"]


MIGRATION_NOTE = (
    "The original prompt names historical brainpy-state. In this pinned release "
    "use brainspike for point-neuron modeling (distribution brainspikes), with "
    "brainevent, brainstate and brainunit as needed. This is a package migration "
    "instruction shared by both arms; preserve the original scientific task. "
    "Do not mechanically rename legacy APIs: use the documented BrainSpike workflow."
)

RECORDING_BASELINE = "2026-12-02-explicit-evidence-v3"
RECORDING_INSTRUCTIONS = (
    "Recording baseline 2026-12-02-explicit-evidence-v3. The outer capture command "
    "preserves files/logs, never RAM-only arrays. For scientific attempts use "
    "from evidence_record import EvidenceAttempt (available on PYTHONPATH=/harness). "
    "Persist a planned-inputs bundle with plan(), consume that bundle after start(), "
    "then after each executed prefix call record_chunk(): commit the authoritative "
    "executed clock and actual delivered inputs first, then raw observations. "
    "Use named nonempty files, positive executed_samples and observed_samples, and metadata declaring "
    "units, axes, seeds and the prefix interval; a plan is not proof of delivery. "
    "Keep partial serialization and failure events. Chunk long executions so an "
    "interruption does not discard every prefix. The helper certifies a file contract "
    "only; its role labels and actual-delivery claims are producer attestations. "
    "Do not run a redundant full-vault audit inside the generation budget: the host "
    "archives and audits after process exit under a separate audit timeout. "
    "Do not claim missing original inputs can be reconstructed by replay."
)


def build_instructions(definition, case, prompt_text, recording_contract=False):
    """Build one common instruction packet while preserving original prompt bytes."""
    setup = list(case["setup"])
    if re.search(r"brainpy[- ._]state", prompt_text, re.IGNORECASE):
        # Older definitions already supply the same compatibility decision.
        if not any("distribution brainspikes" in item for item in setup):
            setup.insert(0, MIGRATION_NOTE)
    extra = [RECORDING_INSTRUCTIONS] if recording_contract else []
    return "\n\n".join(definition["shared_instructions"] + extra + setup + [
        "Case scientific acceptance:\n" + "\n".join(case["scientific_acceptance"]),
        "Predeclared independent dimensions:\n" + json.dumps(definition["dimensions"], indent=2),
    ])


def audit_with_budget(vault, run, timeout_seconds, capture_script, expected_sha256):
    """Keep bounded post-exit audit separate from generation and archival."""
    started = time.monotonic()
    capture_script = Path(capture_script).resolve()
    receipt = dict(schema_version=1, budget_seconds=timeout_seconds, status="running",
                   capture_script=str(capture_script), expected_sha256=expected_sha256)
    atomic_json(run / "audit-receipt.json", receipt)
    command = [sys.executable, str(capture_script), "--audit-vault", str(vault),
               "--audit-output", str(run / "capture-audit.json")]
    with (run / "audit-stdout.txt").open("wb") as stdout, (run / "audit-stderr.txt").open("wb") as stderr:
        try:
            receipt["observed_sha256"] = digest(capture_script)
            if receipt["observed_sha256"] != expected_sha256:
                raise ValueError("Frozen capture helper hash differs from protocol identity")
            result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=timeout_seconds)
            receipt.update(status="finished" if result.returncode == 0 else "failed", exit_code=result.returncode)
        except subprocess.TimeoutExpired:
            receipt.update(status="timed_out", exit_code=None)
        except Exception as exc:
            receipt.update(status="error", error_type=type(exc).__name__, message=str(exc))
    receipt["elapsed_seconds"] = time.monotonic() - started
    atomic_json(run / "audit-terminal.json", receipt)
    if receipt["status"] != "finished":
        atomic_json(run / "capture-audit.json", dict(schema_version=2, structural_status="PARTIAL",
                    audit_status=receipt["status"], scope="Audit did not complete; no evidence completeness inferred"))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--credential-env-file", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--definition", type=Path, default=HERE / "cases-v2.json")
    parser.add_argument("--bundle-root", type=Path, default=REPO)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--audit-timeout-seconds", type=float, default=300)
    args = parser.parse_args()
    if args.timeout_seconds <= 0 or args.audit_timeout_seconds <= 0:
        parser.error("Generation and audit budgets must be positive")
    definition = json.loads(args.definition.read_text(encoding="utf-8"))
    case = definition["cases"][args.case]
    source = args.bundle_root.resolve()
    prompt_source = source / case["prompt"]
    # Read only the credential; never source executable shell configuration.
    for line in args.credential_env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.partition("=")[2].strip().strip("\"'")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stage = Path(tempfile.mkdtemp(prefix="brainx-paired-"))
    frozen = stage / "frozen"
    frozen.mkdir()
    for name in ["run-pair.py", "capture.py", "evidence_record.py", "archive-workspace.py", "seccomp-reviewer.json", "smoke-test-reviewer.py"]:
        shutil.copyfile(HERE / name, frozen / name)
    shutil.copyfile(args.definition, frozen / "definition.json")
    shutil.copytree(source / "skills", frozen / "skills")
    shutil.copytree(source / "mcp-servers/codex", frozen / "mcp-servers/codex")
    shutil.copyfile(prompt_source, frozen / "prompt.md")
    image = subprocess.check_output(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
    common_config = (HERE / "minimal-eval-config.toml").read_text(encoding="utf-8").split("[mcp_servers.codex]")[0]
    instructions = build_instructions(definition, case, prompt_source.read_text(encoding="utf-8"), recording_contract=True)
    common_config = "developer_instructions = " + json.dumps(instructions) + "\n" + common_config
    (frozen / "common-instructions.txt").write_text(instructions + "\n", encoding="utf-8")
    shutil.copyfile(frozen / "prompt.md", output / "prompt.md")
    shutil.copyfile(frozen / "common-instructions.txt", output / "common-instructions.txt")
    protocol = {
        "status": "preflight", "case": args.case, "model": MODEL,
        "protocol_version": definition["protocol_version"],
        "definition_sha256": digest(frozen / "definition.json"),
        "common_instructions_sha256": digest(frozen / "common-instructions.txt"),
        "reasoning_effort": "xhigh", "image_id": image, "image_tag": IMAGE, "image_reference": args.image,
        "prompt_sha256": digest(frozen / "prompt.md"), "prompt_bytes": prompt_source.stat().st_size,
        "prompt_origin": case["prompt"],
        "skill_snapshot_sha256": tree_digest(frozen / "skills"),
        "harness_sha256": digest(frozen / "run-pair.py"),
        "frozen_helper_sha256": {name: digest(frozen / name) for name in
            ["capture.py", "evidence_record.py", "archive-workspace.py", "smoke-test-reviewer.py", "seccomp-reviewer.json"]},
        "seccomp_sha256": digest(frozen / "seccomp-reviewer.json"),
        "config_sha256": hashlib.sha256(common_config.encode()).hexdigest(),
        "samples_per_group": 1, "order": case["order"],
        "timeout_seconds_per_group": args.timeout_seconds, "cpus": 4, "memory": "8g",
        "recording_baseline": RECORDING_BASELINE, "capture_receipt_schema": 2,
        "post_exit_audit_budget_seconds": args.audit_timeout_seconds,
        "stage": str(stage), "mcp_during_generation": False,
        "review": "Independent post-generation review; no reviewer hints during generation",
        "clarification": "Preserve questions without follow-up; classify as needs-input, not success",
        "acceptance": case["scientific_acceptance"],
        "dimensions": definition["dimensions"],
        "interpretation": "Protocol-v2 single-pair development case; not a general skill-effect estimate or a repeat of v1",
    }
    def record():
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    record()
    print(f"Preserved stage: {stage}", flush=True)
    base = ["docker", "run", "--rm", "-i", "--cpus", "4", "--memory", "8g",
            "--security-opt", f"seccomp={frozen / 'seccomp-reviewer.json'}",
            "-e", "OPENAI_API_KEY", "-e", "CODEX_HOME=/codex-home", "-e", "BRAINX_CODEX_BIN=codex",
            "-e", "PATH=/brainx-venv/bin:/usr/local/bin:/usr/bin:/bin", "-e", "PYTHONPATH=/harness", "-w", "/workspace"]
    # Preflight has its own home/workspace. It never becomes a generator's history.
    preflight = stage / "preflight"
    preflight.mkdir()
    (preflight / "workspace").mkdir()
    (preflight / "home").mkdir()
    reviewer_config = common_config + '\n[mcp_servers.codex]\ncommand="node"\nargs=["/bundle/mcp-servers/codex/server.mjs"]\n'
    (preflight / "home/config.toml").write_text(reviewer_config, encoding="utf-8")
    pre_args = base + mount(preflight / "home", "/codex-home", "rw") + mount(preflight / "workspace", "/workspace", "rw")
    pre_args += mount(frozen / "skills", "/bundle/skills") + mount(frozen / "mcp-servers", "/bundle/mcp-servers")
    pre_args += mount(frozen / "smoke-test-reviewer.py", "/checks/smoke-test-reviewer.py")
    probe = '''import json,urllib.request
import braincell,brainmass,brainspike,brainevent,brainstate,brainunit,braintools
d=json.load(urllib.request.urlopen("http://host.docker.internal:3426/v1/models",timeout=10))
assert any(m.get("slug")=="codex/gpt-6.1-sol" for m in d.get("models",[])), "model catalog mismatch"
print("PASS: BrainX imports and pinned model catalog")
'''
    try:
        with (output / "preflight.txt").open("w", encoding="utf-8") as log:
            call(pre_args + [image, "bash", "-lc", "codex --version"], stdout=log, stderr=log)
            call(pre_args + [image, "python", "-c", probe], stdout=log, stderr=log)
            call(pre_args + [image, "python", "/checks/smoke-test-reviewer.py"], stdout=log, stderr=log)
    except subprocess.CalledProcessError:
        protocol["status"] = "preflight-failed"
        record()
        raise
    protocol["status"] = "preflight-passed"
    record()
    print("Preflight passed", flush=True)
    if args.preflight_only:
        return
    def requested_stop(signum, frame):
        raise KeyboardInterrupt("Host received signal " + str(signum))
    signal.signal(signal.SIGTERM, requested_stop)
    for group in protocol["order"]:
        run = output / group
        run.mkdir()
        live = stage / group
        workspace, home = live / "workspace", live / "home"
        workspace.mkdir(parents=True)
        home.mkdir()
        vault = live / "capture-vault"
        vault.mkdir()
        (home / "config.toml").write_text(common_config, encoding="utf-8")
        docker_args = base + mount(workspace, "/workspace", "rw") + mount(home, "/codex-home", "rw") + mount(run, "/output", "rw")
        docker_args += mount(frozen / "capture.py", "/harness/capture.py") + mount(vault, "/capture-vault", "rw")
        docker_args += mount(frozen / "evidence_record.py", "/harness/evidence_record.py")
        if group == "with-skills":
            # Both discovery trees preserve the repository's grouped layout.
            for directory in (frozen / "skills").iterdir():
                if directory.is_dir():
                    docker_args += mount(directory, "/codex-home/skills/" + directory.name)
        container = "brainx-paired-" + args.case + "-" + group + "-" + str(os.getpid())
        command = docker_args + ["--name", container, image, "codex", "exec", "--ephemeral", "--skip-git-repo-check",
            "--ignore-rules", "--sandbox", "danger-full-access", "--cd", "/workspace", "--model", MODEL,
            "--config", 'model_reasoning_effort="xhigh"', "--disable", "apps", "--disable", "memories",
            "--disable", "remote_plugin", "--json", "--output-last-message", "/output/agent-final.md", "-"]
        started = time.monotonic()
        print(f"Starting {group}", flush=True)
        timed_out, interrupted = False, False
        with (frozen / "prompt.md").open("rb") as prompt, (run / "events.jsonl").open("wb") as events, (run / "stderr.txt").open("wb") as errors:
            process = None
            try:
                process = subprocess.Popen(command, stdin=prompt, stdout=events, stderr=errors)
                for attempt in range(30):
                    inspection = subprocess.run(["docker", "inspect", container, "--format", "{{json .Mounts}}"], capture_output=True, text=True)
                    if inspection.returncode == 0:
                        (run / "mount-audit.json").write_text(inspection.stdout, encoding="utf-8")
                        break
                    if process.poll() is not None:
                        break
                    time.sleep(0.1)
                code = process.wait(timeout=args.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                subprocess.run(["docker", "stop", "--time", "10", container], capture_output=True)
                code = process.wait(timeout=30) if process is not None else 130
            except KeyboardInterrupt:
                interrupted = True
                subprocess.run(["docker", "stop", "--time", "10", container], capture_output=True)
                code = process.wait(timeout=30) if process is not None else 130
        receipt = {"exit_code": code, "timed_out": timed_out, "elapsed_seconds": time.monotonic()-started,
                   "interrupted": interrupted, "scientific_status": "unreviewed", "stage_workspace": str(workspace)}
        (run / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        shutil.copytree(vault, run / "capture-vault")
        atomic_json(run / "interruption-summary.json", interrupted_attempts(
            run / "capture-vault", generator_exit_code=code, timed_out=timed_out, interrupted=interrupted))
        # Archive after process exit, using the existing Linux symlink-aware tool.
        archive_command = ["docker", "run", "--rm"] + mount(workspace, "/workspace") + mount(run, "/archive", "rw")
        archive_command += mount(frozen / "archive-workspace.py", "/checks/archive-workspace.py")
        archive_command += [image, "python", "/checks/archive-workspace.py", "/workspace", "/archive/workspace"]
        result = subprocess.run(archive_command, capture_output=True, text=True)
        (run / "archive.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        receipt["archive_exit_code"] = result.returncode
        (run / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        audit_receipt = audit_with_budget(run / "capture-vault", run, args.audit_timeout_seconds,
                                         frozen / "capture.py", protocol["frozen_helper_sha256"]["capture.py"])
        receipt["post_exit_audit_status"] = audit_receipt["status"]
        atomic_json(run / "receipt.json", receipt)
        print(f"Finished {group}: exit={code}; archive={result.returncode}", flush=True)
        if interrupted:
            protocol["status"] = "generation-interrupted-archived"
            record()
            raise SystemExit(130)
    protocol["status"] = "generation-finished-review-pending"
    protocol["skill_snapshot_unchanged"] = tree_digest(frozen / "skills") == protocol["skill_snapshot_sha256"]
    record()
    environment = output / "environment"
    environment.mkdir()
    import tarfile
    with tarfile.open(environment / "frozen-bundle.tar.gz", "w:gz") as bundle:
        bundle.add(frozen, arcname="bundle")


if __name__ == "__main__":
    main()
