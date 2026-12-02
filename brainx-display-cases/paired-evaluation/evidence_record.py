"""Explicit, append-only evidence commits for producer-owned executed data.

No RAM inspection or automatic certification of actual delivery is performed.
The producer executes from committed planned inputs, then commits each actual
executed prefix's clock/inputs before serializing its observations.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import time

SCHEMA_VERSION = 1
CHUNK_BYTES = 1024 * 1024


def _json(path, value):
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(".pending-json-" + path.name + "-" + str(time.time_ns()))
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(temporary, path)


class EvidenceAttempt:
    """One new directory per attempt; use inside the outer capture command."""
    def __init__(self, root, metadata):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.started, self.closed, self.chunks = False, False, {}
        self._event("created")
        try:
            _json(self.root / "receipt.json", dict(schema_version=SCHEMA_VERSION,
                  status="open", created_unix=time.time(), metadata=metadata,
                  scope="Producer-attested file evidence, not automatic scientific verification"))
        except BaseException as exc:
            self._event("initialization_failed", error_type=type(exc).__name__, message=str(exc))
            self.close(exc)
            raise

    def _event(self, event, **fields):
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=event, unix=time.time(), **fields), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _bundle(self, name, writer, roles, metadata):
        if self.closed:
            raise ValueError("Attempt is closed")
        target = self.root / name
        if target.exists():
            raise FileExistsError(target)
        pending = self.root / (".pending-" + name + "-" + str(time.time_ns()))
        pending.mkdir()
        self._event("serialization_started", bundle=name)
        try:
            writer(pending)
            entries = []
            for path in sorted(pending.rglob("*")):
                if path.is_symlink():
                    raise ValueError("Evidence bundles must not contain symlinks")
                if path.is_file():
                    digest, size = hashlib.sha256(), 0
                    # Windows fsync requires a writable descriptor. The writer
                    # has returned; reopening here flushes exactly these bytes.
                    with path.open("rb+") as stream:
                        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
                            digest.update(chunk)
                            size += len(chunk)
                        os.fsync(stream.fileno())
                    entries.append(dict(path=path.relative_to(pending).as_posix(), bytes=size,
                                        sha256=digest.hexdigest()))
            by_name = {entry["path"]: entry for entry in entries}
            for role, names in roles.items():
                if not names:
                    raise ValueError("Required evidence role is empty: " + role)
                for file_name in names:
                    if file_name not in by_name or by_name[file_name]["bytes"] == 0:
                        raise ValueError("Required evidence file is missing or empty: " + str(file_name))
            if "manifest.json" in by_name:
                raise ValueError("manifest.json is reserved")
            _json(pending / "manifest.json", dict(schema_version=SCHEMA_VERSION, bundle=name,
                  roles=roles, files=entries, metadata=metadata,
                  interpretation="Role names and actual-execution claims are producer attestations"))
            os.rename(pending, target)
            self._event("bundle_committed", bundle=name)
            return target
        except BaseException as exc:
            # Keep any partial bytes under .pending; never promote them to a commit.
            self._event("serialization_failed", bundle=name, pending=pending.name,
                        error_type=type(exc).__name__, message=str(exc))
            raise

    def plan(self, writer, *, clock_file, input_files, metadata=None):
        """Persist prospective inputs. These are not evidence of actual execution."""
        if self.started:
            raise ValueError("Commit the plan before starting execution")
        return self._bundle("planned-inputs", writer,
                            {"planned_clock": [clock_file], "planned_inputs": list(input_files)}, metadata)

    def start(self):
        """Call only when execution will consume the committed planned-inputs."""
        if self.started or self.closed or not (self.root / "planned-inputs/manifest.json").is_file():
            raise ValueError("Start requires one committed input plan and an open attempt")
        self.started = True
        self._event("execution_started", plan="planned-inputs", actual_execution_verified=False)
        return self.root / "planned-inputs"

    def record_chunk(self, label, write_delivery, write_observations, *, executed_samples, observed_samples,
                     clock_file, input_files, observation_files, metadata=None):
        """After execution, commit actual prefix clock/inputs before its observations.

        Producers must supply actual executed clocks/deliveries, not full planned
        arrays. For stochastic input, save the actual realization and units.
        """
        if not self.started or self.closed:
            raise ValueError("Chunk recording requires an active execution")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in self.chunks:
            raise ValueError("Use a new simple chunk label")
        if isinstance(executed_samples, bool) or not isinstance(executed_samples, int) or executed_samples <= 0:
            raise ValueError("Executed samples must be a positive integer")
        if isinstance(observed_samples, bool) or not isinstance(observed_samples, int) or observed_samples <= 0:
            raise ValueError("Observed samples must be a positive integer")
        metadata = dict(metadata or {}, executed_samples=executed_samples,
                        observed_samples=observed_samples,
                        actual_delivery="producer_attested", automatic_verification=False)
        self.chunks[label] = False
        self._bundle(label + "-delivery", write_delivery,
                     {"executed_clock": [clock_file], "delivered_inputs": list(input_files)}, metadata)
        self._bundle(label + "-observations", write_observations,
                     {"observations": list(observation_files)}, metadata)
        self.chunks[label] = True
        self._event("chunk_committed", label=label, executed_samples=executed_samples)

    def close(self, error=None):
        if self.closed:
            return
        complete = self.started and bool(self.chunks) and all(self.chunks.values()) and error is None
        terminal = dict(schema_version=SCHEMA_VERSION, ended_unix=time.time(),
                        status="contract_complete" if complete else "incomplete", chunks=self.chunks,
                        error=None if error is None else dict(type=type(error).__name__, message=str(error)),
                        scope="File contract only; does not establish scientific completeness or verify clock/input semantics")
        self._event("terminal", **terminal)
        _json(self.root / "terminal.json", terminal)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close(exc)
        return False
