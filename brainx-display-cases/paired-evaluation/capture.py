"""Preserve command files and logs; this recorder cannot recover RAM-only data."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

CHUNK_BYTES = 1024 * 1024


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + str(time.time_ns()))
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_event(path, event, **fields):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event=event, unix=time.time(), **fields), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def snapshot(workspace, vault):
    """Stream immutable objects without following workspace symlinks."""
    objects = vault / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(workspace.rglob("*")):
        relative = path.relative_to(workspace)
        if any(part in {"__pycache__", ".git", ".pytest_cache"} for part in relative.parts):
            continue
        if path.is_symlink():
            entries.append({"path": relative.as_posix(), "type": "symlink", "target": os.readlink(path)})
        elif path.is_file():
            digest, size = hashlib.sha256(), 0
            # The copied stream, rather than a later reread of the source, defines the object.
            with tempfile.NamedTemporaryFile(dir=objects, prefix=".pending-", delete=False) as output:
                temporary = Path(output.name)
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                output.flush()
                os.fsync(output.fileno())
            sha = digest.hexdigest()
            target = objects / sha
            try:
                if target.exists():
                    if file_digest(target) != sha:
                        raise ValueError("Previously captured object was modified")
                else:
                    try:
                        # Windows rename does not replace an existing (possibly
                        # open) target. POSIX may replace it with identical bytes.
                        os.rename(temporary, target)
                    except (FileExistsError, PermissionError):
                        if not target.exists() or file_digest(target) != sha:
                            raise
                entries.append({"path": relative.as_posix(), "type": "file", "sha256": sha, "bytes": size})
            finally:
                temporary.unlink(missing_ok=True)
    return entries


class CaptureInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


def stop_process(process):
    """Clean the POSIX group independently of leader liveness.

    Windows cleanup covers the direct child only; it is not process-tree
    containment. Inherited pipes that do not finish remain incomplete evidence.
    """
    if os.name == "posix":
        def signal_group(signum):
            try:
                os.killpg(process.pid, signum)
                return True
            except ProcessLookupError:
                return False
        leader_exited = process.poll() is not None
        present = signal_group(0)
        result = dict(scope="posix_process_group", residual_after_leader_exit=leader_exited and present,
                      escalated=False, quiescent=not present)
        if present:
            deadline = time.monotonic() + 2
            signal_group(signal.SIGTERM)
            try:
                process.wait(timeout=max(0.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            while time.monotonic() < deadline and signal_group(0):
                time.sleep(0.02)
            if signal_group(0):
                result["escalated"] = True
                signal_group(signal.SIGKILL)
            process.wait(timeout=5)
            # Zombies may remain until the container init reaps them. Do not
            # claim quiescence if the original group is still addressable.
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and signal_group(0):
                time.sleep(0.02)
            result["quiescent"] = not signal_group(0)
        else:
            process.wait(timeout=5)
        return result
    result = dict(scope="windows_direct_child_only", residual_after_leader_exit=False,
                  escalated=False, quiescent=None)
    if process.poll() is not None:
        return result
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        result["escalated"] = True
        process.kill()
        process.wait(timeout=5)
    return result


def execute(label, command, workspace, vault, timeout_seconds=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("Use a simple label without path separators")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("Timeout must be positive")
    workspace, vault = workspace.resolve(), vault.resolve()
    if workspace == vault or workspace in vault.parents or vault in workspace.parents:
        raise ValueError("Capture vault and workspace must be disjoint")
    vault.mkdir(parents=True, exist_ok=True)
    attempt = vault / (str(time.time_ns()) + "-" + label)
    attempt.mkdir()
    receipt = {"schema_version": 2, "label": label, "command": command,
               "started_unix": time.time(), "status": "running", "exit_code": None,
               "timeout_seconds": timeout_seconds}
    # Initial identity is immutable. Completion is a separate terminal record.
    atomic_json(attempt / "receipt.json", receipt)
    events = attempt / "events.jsonl"
    append_event(events, "created")
    process, threads, forwarding_errors = None, [], []
    stdout, stderr = None, None
    log_stack = ExitStack()
    forwarding_failed = threading.Event()
    cleanup = None
    code, status, reason, phase, error = 1, "incomplete", "recorder_error", "before", None
    previous_handlers, received_signals = {}, []
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, frame):
            # Queue interruptions rather than raising asynchronously inside
            # cleanup. The controller observes them at safe checkpoints.
            received_signals.append(int(signum))
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, interrupted)
    try:
        atomic_json(attempt / "before.json", snapshot(workspace, vault))
        append_event(events, "before_committed")
        if received_signals:
            raise CaptureInterrupted(received_signals[0])
        phase = "command"
        stdout = log_stack.enter_context((attempt / "stdout.txt").open("wb"))
        stderr = log_stack.enter_context((attempt / "stderr.txt").open("wb"))
        process = subprocess.Popen(command, cwd=workspace, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=os.name == "posix")
        append_event(events, "command_started", pid=process.pid)
        def forward(stream, archive, console):
            try:
                for chunk in iter(lambda: stream.read1(65536), b""):
                    archive.write(chunk)
                    archive.flush()
                    try:
                        console.write(chunk)
                        console.flush()
                    except (BrokenPipeError, OSError):
                        pass
            except Exception as exc:
                forwarding_errors.append(type(exc).__name__ + ": " + str(exc))
                forwarding_failed.set()
        threads = [threading.Thread(target=forward, args=(process.stdout, stdout, sys.stdout.buffer), daemon=True),
                   threading.Thread(target=forward, args=(process.stderr, stderr, sys.stderr.buffer), daemon=True)]
        for thread in threads:
            thread.start()
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while True:
            if received_signals:
                raise CaptureInterrupted(received_signals[0])
            if forwarding_failed.is_set():
                code, reason = 1, "log_forwarding_error"
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout_seconds)
            try:
                code = process.wait(timeout=0.05)
                status, reason = "finished", "command_exited"
                break
            except subprocess.TimeoutExpired:
                pass
    except subprocess.TimeoutExpired:
        code, reason = 124, "timeout"
    except (CaptureInterrupted, KeyboardInterrupt) as exc:
        signum = exc.signum if isinstance(exc, CaptureInterrupted) else signal.SIGINT
        code, reason = 128 + int(signum), "interrupted"
        error = {"type": type(exc).__name__, "signal": int(signum)}
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "phase": phase}
    finally:
        # Every launched process reaches this single finalizer, even if its
        # leader already exited or the controller failed. Signal handlers keep
        # queuing repeated TERM/INT throughout cleanup and log finalization.
        try:
            if process is not None:
                try:
                    append_event(events, "process_cleanup_started", pid=process.pid)
                except Exception as exc:
                    forwarding_errors.append("Cleanup event: " + type(exc).__name__ + ": " + str(exc))
                try:
                    cleanup = stop_process(process)
                except Exception as exc:
                    cleanup = dict(scope="posix_process_group" if os.name == "posix" else "windows_direct_child_only",
                                   residual_after_leader_exit=True, escalated=False, quiescent=False,
                                   error_type=type(exc).__name__, message=str(exc))
                    status = "incomplete"
                if cleanup["residual_after_leader_exit"] or cleanup["quiescent"] is False:
                    status = "incomplete"
                for thread in threads:
                    if thread.ident is not None:
                        thread.join(timeout=5)
                if any(thread.is_alive() for thread in threads):
                    forwarding_errors.append("Log forwarding did not finish")
                else:
                    process.stdout.close()
                    process.stderr.close()
            for stream in (stdout, stderr):
                if stream is not None:
                    try:
                        stream.flush()
                        os.fsync(stream.fileno())
                    except Exception as exc:
                        forwarding_errors.append("Log finalization: " + type(exc).__name__ + ": " + str(exc))
            try:
                log_stack.close()
            except Exception as exc:
                forwarding_errors.append("Log close: " + type(exc).__name__ + ": " + str(exc))
            if process is not None:
                append_event(events, "process_cleanup", **cleanup)
                append_event(events, "log_finalized", threads_finished=not any(thread.is_alive() for thread in threads))
                append_event(events, "command_exited", exit_code=process.returncode)
            if received_signals:
                code, reason = 128 + received_signals[0], "interrupted"
                error = dict(type="CaptureInterrupted", signal=received_signals[0])
                append_event(events, "interruptions_deferred", signals=list(received_signals))
            if error or reason != "command_exited":
                status = "incomplete"
            append_event(events, "execution_outcome", reason=reason, exit_code=code, error=error)
            try:
                atomic_json(attempt / "after.json", snapshot(workspace, vault))
                append_event(events, "after_committed")
            except Exception as exc:
                status = "incomplete"
                append_event(events, "snapshot_failed", phase="after", error_type=type(exc).__name__, message=str(exc))
            if forwarding_errors:
                status = "incomplete"
                append_event(events, "log_forwarding_failed", errors=forwarding_errors)
            if received_signals:
                code, reason, status = 128 + received_signals[0], "interrupted", "incomplete"
                error = dict(type="CaptureInterrupted", signal=received_signals[0])
            if status != "finished" and code == 0:
                code = 1
            terminal = dict(schema_version=2, status=status, exit_code=code, ended_unix=time.time(),
                            reason=reason, error=error, log_errors=forwarding_errors,
                            cleanup=cleanup, received_signals=list(received_signals),
                            command_returncode=None if process is None else process.returncode)
            append_event(events, "terminal", **terminal)
            atomic_json(attempt / "terminal.json", terminal)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    return code if status == "finished" or code else 1


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _manifest(entries):
    if not isinstance(entries, list):
        raise ValueError("Manifest must be a list")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") not in {"file", "symlink"}:
            raise ValueError("Manifest entry must have a supported type")
        path = entry.get("path")
        if not isinstance(path, str) or not path or path.startswith("/") or "\x00" in path or ".." in path.split("/"):
            raise ValueError("Manifest path must be a nonempty relative path")
        if path in seen:
            raise ValueError("Duplicate manifest path")
        seen.add(path)
        if entry["type"] == "file":
            sha, size = entry.get("sha256"), entry.get("bytes")
            if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
                raise ValueError("Invalid object digest")
            if not _integer(size) or size < 0:
                raise ValueError("File entry requires a nonnegative integer size")
        elif not isinstance(entry.get("target"), str) or not entry["target"]:
            raise ValueError("Symlink entry requires a target")
    return entries


def _lifecycle(attempt, receipt, terminal):
    """Validate schema-2 identity, required logs and append-only terminal agreement."""
    if receipt.get("status") != "running" or receipt.get("exit_code") is not None:
        raise ValueError("Schema-2 initial receipt must remain running/null")
    if not isinstance(receipt.get("label"), str) or not receipt["label"]:
        raise ValueError("Receipt label is missing")
    command = receipt.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
        raise ValueError("Receipt command must be a nonempty string list")
    if not _number(receipt.get("started_unix")):
        raise ValueError("Receipt start time is missing")
    if not isinstance(terminal, dict) or not _integer(terminal.get("schema_version")) or terminal["schema_version"] != 2:
        raise ValueError("Invalid schema-2 terminal record")
    if terminal.get("status") not in {"finished", "incomplete"} or not _integer(terminal.get("exit_code")):
        raise ValueError("Terminal status or exit code is invalid")
    if not _number(terminal.get("ended_unix")) or not isinstance(terminal.get("reason"), str):
        raise ValueError("Terminal time or reason is missing")
    if "error" not in terminal or not isinstance(terminal.get("log_errors"), list) or not all(isinstance(item, str) for item in terminal["log_errors"]) or "command_returncode" not in terminal:
        raise ValueError("Terminal recorder/command fields are missing or invalid")
    if terminal["command_returncode"] is not None and not _integer(terminal["command_returncode"]):
        raise ValueError("Terminal command return code is invalid")
    events_path = attempt / "events.jsonl"
    if not events_path.is_file() or events_path.is_symlink():
        raise ValueError("Schema-2 lifecycle events are missing")
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    if not events or any(not isinstance(e, dict) or not isinstance(e.get("event"), str) or
                         not _number(e.get("unix")) for e in events):
        raise ValueError("Malformed lifecycle events")
    names = [e["event"] for e in events]
    if names[0] != "created" or names[-1] != "terminal" or names.count("terminal") != 1:
        raise ValueError("Lifecycle creation/termination is missing or duplicated")
    if {key: value for key, value in events[-1].items() if key not in {"event", "unix"}} != terminal:
        raise ValueError("Terminal event and terminal.json disagree")
    for name in ("stdout.txt", "stderr.txt"):
        path = attempt / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Schema-2 command log is missing: " + name)
    if terminal["status"] == "finished":
        required = ["created", "before_committed", "command_started", "process_cleanup",
                    "command_exited", "execution_outcome", "after_committed", "terminal"]
        # Revision-1 schema 2 did not include process_cleanup, so accept its
        # absence there while requiring the original ordered lifecycle.
        if "cleanup" not in terminal:
            required.remove("process_cleanup")
        if "received_signals" in terminal:
            required.insert(required.index("process_cleanup"), "process_cleanup_started")
            required.insert(required.index("command_exited"), "log_finalized")
        if any(names.count(name) != 1 for name in required) or [names.index(name) for name in required] != sorted(names.index(name) for name in required):
            raise ValueError("Finished lifecycle phases are missing, duplicated or out of order")
        if terminal["reason"] != "command_exited" or terminal.get("command_returncode") != terminal["exit_code"]:
            raise ValueError("Finished command outcome is inconsistent")
        if terminal.get("error") is not None or terminal.get("log_errors"):
            raise ValueError("Finished terminal contains recorder errors")
        if any(name in names for name in ("snapshot_failed", "log_forwarding_failed")):
            raise ValueError("Finished lifecycle contains failure events")
        exited = events[names.index("command_exited")]
        outcome = events[names.index("execution_outcome")]
        if exited.get("exit_code") != terminal["exit_code"] or outcome.get("exit_code") != terminal["exit_code"] or outcome.get("reason") != terminal["reason"] or outcome.get("error") != terminal.get("error"):
            raise ValueError("Lifecycle command outcome and terminal disagree")
        cleanup = terminal.get("cleanup")
        if "cleanup" in terminal:
            if not isinstance(cleanup, dict) or cleanup.get("scope") not in {"posix_process_group", "windows_direct_child_only"} or not isinstance(cleanup.get("residual_after_leader_exit"), bool) or not isinstance(cleanup.get("escalated"), bool):
                raise ValueError("Process cleanup fields are malformed")
            if cleanup["scope"] == "posix_process_group" and not isinstance(cleanup.get("quiescent"), bool):
                raise ValueError("POSIX group quiescence is missing")
        if cleanup is not None and (cleanup.get("residual_after_leader_exit") or cleanup.get("quiescent") is False):
            raise ValueError("Finished terminal contains unresolved process cleanup")
        if cleanup is not None and {key: value for key, value in events[names.index("process_cleanup")].items() if key not in {"event", "unix"}} != cleanup:
            raise ValueError("Process cleanup event and terminal disagree")
        if "received_signals" in terminal and (terminal["received_signals"] != [] or events[names.index("log_finalized")].get("threads_finished") is not True):
            raise ValueError("Finished lifecycle has pending signals or unfinished logs")


def audit(vault):
    attempts = sorted(path for path in vault.iterdir() if path.is_dir() and path.name != "objects")
    missing, damaged, incomplete, errors, verified = set(), set(), set(), [], {}
    failed = 0
    for attempt in attempts:
        try:
            receipt = json.loads((attempt / "receipt.json").read_text(encoding="utf-8"))
            if not isinstance(receipt, dict) or not _integer(receipt.get("schema_version", 1)) or receipt.get("schema_version", 1) not in (1, 2):
                raise ValueError("Unsupported receipt schema")
            terminal = receipt
            if receipt.get("schema_version", 1) == 2:
                terminal = json.loads((attempt / "terminal.json").read_text(encoding="utf-8"))
                _lifecycle(attempt, receipt, terminal)
            elif terminal.get("status") == "finished" and not _integer(terminal.get("exit_code")):
                raise ValueError("Finished legacy receipt requires an exit code")
            failed += terminal.get("exit_code") not in (None, 0)
            if terminal.get("status") != "finished":
                incomplete.add(attempt.name)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            incomplete.add(attempt.name)
            errors.append(dict(path=attempt.name, error_type=type(exc).__name__, message=str(exc)))
        for phase in ["before", "after"]:
            try:
                entries = _manifest(json.loads((attempt / (phase + ".json")).read_text(encoding="utf-8")))
                for entry in entries:
                    if entry["type"] != "file":
                        continue
                    sha = entry["sha256"]
                    target = vault / "objects" / sha
                    if not target.is_file() or target.is_symlink():
                        missing.add(sha)
                    else:
                        if sha not in verified:
                            verified[sha] = (file_digest(target), target.stat().st_size)
                        digest, size = verified[sha]
                        if digest != sha:
                            damaged.add(sha)
                        if size != entry["bytes"]:
                            raise ValueError("Manifest file size differs from object: " + entry["path"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                incomplete.add(attempt.name + "/" + phase)
                errors.append(dict(path=attempt.name + "/" + phase, error_type=type(exc).__name__, message=str(exc)))
    return {"schema_version": 2, "attempts": len(attempts), "failed_commands": failed,
            "incomplete": sorted(incomplete), "missing_objects": sorted(missing),
            "damaged_objects": sorted(damaged), "errors": errors, "objects_hashed": len(verified),
            "structural_status": "MISSING" if not attempts else
                "PARTIAL" if missing or damaged or incomplete else "STRUCTURALLY_COMPLETE",
            "scope": "Checks captured bytes only; does not prove recorder coverage or scientific raw-data sufficiency"}


def interrupted_attempts(vault, **observer):
    """Describe unfinished receipts without manufacturing their terminal/after files."""
    result = []
    for attempt in sorted(vault.iterdir()):
        if not attempt.is_dir() or attempt.name == "objects":
            continue
        try:
            receipt = json.loads((attempt / "receipt.json").read_text(encoding="utf-8"))
            terminal = attempt / "terminal.json"
            if receipt.get("schema_version", 1) >= 2:
                finished = terminal.exists() and json.loads(terminal.read_text(encoding="utf-8")).get("status") == "finished"
            else:
                finished = receipt.get("status") == "finished"
            if not finished or not (attempt / "after.json").exists():
                result.append(dict(attempt=attempt.name, receipt_status=receipt.get("status"),
                                   terminal_present=terminal.exists(), after_present=(attempt / "after.json").exists()))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            result.append(dict(attempt=attempt.name, error_type=type(exc).__name__, message=str(exc)))
    return dict(schema_version=2, observed_unix=time.time(), observer=observer, unfinished=result,
                scope="Post-exit observation only; missing original evidence remains missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-vault", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--vault", type=Path, default=Path("/capture-vault"))
    parser.add_argument("label", nargs="?")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.audit_vault:
        result = audit(args.audit_vault)
        if args.audit_output:
            atomic_json(args.audit_output, result)
        else:
            print(json.dumps(result, indent=2))
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.label or not command:
        parser.error("Provide LABEL -- COMMAND or --audit-vault PATH")
    raise SystemExit(execute(args.label, command, Path.cwd(), args.vault, args.timeout_seconds))


if __name__ == "__main__":
    main()
