"""Atomic promotion and exactly-once submission of verified patches."""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

from .candidates import Candidate, sha256_file


def promote(candidate: Candidate, patches_dir: Path) -> Path:
    if sha256_file(candidate.path) != candidate.sha256:
        raise ValueError("candidate mutated before promotion")
    patches_dir.mkdir(parents=True, exist_ok=True)
    destination = patches_dir / f"verified-{candidate.sha256[:16]}.diff"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"promotion destination already exists: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=".promoting-", suffix=".diff", dir=patches_dir)
    try:
        with os.fdopen(fd, "wb") as output, candidate.path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if sha256_file(Path(temporary)) != candidate.sha256:
            raise ValueError("promoted bytes do not match verified candidate")
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return destination


class SubmitOnce:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempted = False

    def submit(self, submitter, data_type, path: Path) -> None:
        with self._lock:
            if self._attempted:
                raise RuntimeError("patch submission was already attempted")
            self._attempted = True
        submitter(data_type, path)
