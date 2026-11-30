"""Safe discovery and immutable identification of agent patch candidates."""

from __future__ import annotations

import hashlib
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    path: Path
    sha256: str
    size: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_candidate(path: Path, max_bytes: int) -> Candidate:
    if path.name.startswith(".") or path.suffix != ".diff":
        raise ValueError("candidate must be a visible .diff file")
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError("candidate must be a regular, non-symlink file")
    if before.st_size <= 0:
        raise ValueError("candidate is empty")
    if before.st_size > max_bytes:
        raise ValueError(f"candidate exceeds {max_bytes} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        data = b""
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            data += chunk
            if len(data) > max_bytes:
                raise ValueError(f"candidate exceeds {max_bytes} bytes")
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("candidate changed while being read")
    if not data.strip():
        raise ValueError("candidate contains only whitespace")
    return Candidate(path=path, sha256=hashlib.sha256(data).hexdigest(), size=len(data))


def wait_for_candidate(
    directory: Path,
    *,
    max_bytes: int,
    timeout_seconds: float = 2.0,
    stable_polls: int = 3,
    poll_seconds: float = 0.1,
) -> Candidate | None:
    deadline = time.monotonic() + timeout_seconds
    signatures: dict[Path, tuple[int, int]] = {}
    counts: dict[Path, int] = {}
    while time.monotonic() < deadline:
        paths = sorted(directory.glob("*.diff"))
        if len(paths) > 1:
            raise ValueError("attempt produced more than one patch candidate")
        for path in paths:
            try:
                info = path.lstat()
                signature = (info.st_mtime_ns, info.st_size)
                counts[path] = counts.get(path, 0) + 1 if signatures.get(path) == signature else 1
                signatures[path] = signature
                if counts[path] >= stable_polls:
                    return inspect_candidate(path, max_bytes)
            except (OSError, ValueError):
                continue
        time.sleep(poll_seconds)
    return None
