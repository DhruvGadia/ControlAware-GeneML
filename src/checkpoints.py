"""Atomic, versioned, idempotent checkpoints with provenance and linked inputs."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import sys
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .guards import require


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def checksum(value):
    return hashlib.sha256(encode(value)).hexdigest()


def runtime():
    src = Path(__file__).resolve().parent
    code = {
        f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in sorted(src.glob("*.py"))
    }
    return dict(
        source=code,
        python=sys.version.split()[0],
        numpy=np.__version__,
        pandas=pd.__version__,
        system=platform.system(),
        machine=platform.machine(),
        threads={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    )


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False, suffix=".part") as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    # Windows rename refuses a pre-existing destination. On POSIX link achieves
    # the same no-clobber finalization on the destination filesystem.
    try:
        if os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Store:
    """One writer per run. Interrupted temporary files never count as completed work."""

    def __init__(self, root, manifest):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "manifest.json"
        blob = encode(manifest)
        if not path.exists():
            with self.writer():
                if not path.exists():
                    require(
                        not any(self.root.rglob("*.json.gz")),
                        "Missing manifest for existing checkpoints",
                    )
                    _atomic(path, blob)
        require(
            path.read_bytes() == blob,
            "Run manifest changed. Use a new run ID or restore original inputs.",
        )
        self.scope = checksum(manifest)
        self.written = self.reused = 0

    @contextmanager
    def writer(self):
        """Hold an OS lock during a run. Closing or losing the process releases it.

        Leave the lock file in place. Deleting it could permit a second writer to
        lock a different file while a first process still holds the original.
        """
        with (self.root / "writer.lock").open("a+b") as stream:
            try:
                if os.name == "nt":
                    import msvcrt

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    "Cannot obtain exclusive run lock. Check for an active writer."
                ) from exc
            # The OS releases the lock when the stream closes, even on errors.
            yield

    def verify_manifest(self):
        content = (self.root / "manifest.json").read_bytes()
        require(
            hashlib.sha256(content).hexdigest() == self.scope,
            "Run manifest changed before execution",
        )

    def seal_logged(self, phase):
        """A recorded seal publication makes a later missing seal a recovery error."""
        path = self.root / "events.jsonl"
        if not path.exists():
            return False
        key = encode("seals/" + phase)
        with path.open("rb") as stream:
            return any(key in row and b'"event":"saved"' in row for row in stream)

    def file(self, key):
        return self.root / (key + ".json.gz")

    def log(self, key, event, **details):
        record = dict(utc=datetime.now(timezone.utc).isoformat(), step=key, event=event, **details)
        with (self.root / "events.jsonl").open("ab") as f:
            f.write(encode(record) + b"\n")

    def get(self, key, dependencies=None):
        path = self.file(key)
        require(path.is_file(), "Incomplete prerequisite: " + key)
        try:
            obj = json.loads(gzip.decompress(path.read_bytes()))
            h = obj.pop("sha256")
            require(
                checksum(obj) == h and obj["scope"] == self.scope and obj["key"] == key,
                "Checkpoint checksum mismatch",
            )
            if dependencies is not None:
                require(obj["parents"] == list(dependencies), "Wrong parent checkpoints")
            return obj["value"], h
        except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error) as exc:
            raise ValueError("Invalid checkpoint " + key + "; preserve it for review") from exc

    def step(self, key, produce, parents=()):
        if self.file(key).exists():
            value, h = self.get(key, parents)
            self.reused += 1
            return value, h
        try:
            value = produce()
            obj = dict(scope=self.scope, key=key, parents=list(parents), value=value)
            h = checksum(obj)
            data = gzip.compress(encode(dict(**obj, sha256=h)), compresslevel=3, mtime=0)
            _atomic(self.file(key), data)
            self.written += 1
            self.log(key, "saved", sha256=h)
            return value, h
        except BaseException as exc:
            self.log(
                key,
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error_type=type(exc).__name__,
            )
            raise
