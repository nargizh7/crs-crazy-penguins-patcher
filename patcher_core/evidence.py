"""Structured, durable evidence for gated patch decisions."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GateResult:
    stage: str
    passed: bool
    reason: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceStore:
    """Maintains an atomic summary plus an append-only event stream."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.state_path = root / "PATCH_STATE.json"
        self.events_path = root / "events.jsonl"
        self._lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)

    def transition(self, state: str, **fields: Any) -> dict[str, Any]:
        event = {
            "timestamp": time.time(),
            "state": state,
            **fields,
        }
        encoded = json.dumps(event, sort_keys=True, default=str)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as stream:
                stream.write(encoded + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._write_atomic(event)
        return event

    def _write_atomic(self, state: dict[str, Any]) -> None:
        fd, name = tempfile.mkstemp(prefix=".PATCH_STATE.", dir=self.root)
        try:
            # The host evaluator may use a different UID than the container.
            os.fchmod(fd, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(state, stream, indent=2, sort_keys=True, default=str)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.state_path)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass


def sanitize_excerpt(value: str, limit: int = 4000) -> str:
    """Return bounded, printable feedback suitable for the next attempt."""
    printable = "".join(ch if ch.isprintable() or ch in "\n\t" else "?" for ch in value)
    return printable[-limit:]
