"""Build a small, deterministic repair packet from PoV reproduction output."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from .evidence import GateResult, sanitize_excerpt


SANITIZER_ERROR = re.compile(
    r"(?:ERROR:\s*)?(?P<sanitizer>AddressSanitizer|UndefinedBehaviorSanitizer|"
    r"MemorySanitizer|LeakSanitizer)(?::\s*(?P<failure>[^\n]+))?",
    re.IGNORECASE,
)
RUNTIME_ERROR = re.compile(r"runtime error:\s*(?P<failure>[^\n]+)", re.IGNORECASE)
ACCESS = re.compile(r"\b(?P<operation>READ|WRITE) of size (?P<size>\d+)\b", re.IGNORECASE)
SUMMARY = re.compile(r"^\s*SUMMARY:\s*(?P<summary>[^\n]+)", re.MULTILINE)
SOURCE_LOCATION = re.compile(
    r"(?P<path>(?:[A-Za-z]:)?[/\\][^\s:]+?\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx))"
    r":(?P<line>\d+)(?::(?P<column>\d+))?"
)
FRAME_PREFIX = re.compile(r"^\s*#(?P<index>\d+)\s+", re.MULTILINE)
FRAME_FUNCTION = re.compile(r"\bin\s+(?P<function>[^\s(]+)")


@dataclass(frozen=True)
class RepairContextConfig:
    max_log_chars: int = 12_000
    source_context_lines: int = 20
    max_source_chars: int = 16_000
    max_frames: int = 8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_source_path(raw_path: str, source_root: Path | None) -> Path | None:
    """Map a container stack path to a file below a clean source root.

    Sanitizer paths are commonly absolute paths such as
    ``/src/project/src/parser.c``. They must never be opened directly. Instead,
    try suffixes below the trusted clean source root and select the most
    specific existing match.
    """
    if source_root is None:
        return None
    root = source_root.resolve()
    normalized = raw_path.replace("\\", "/")
    parts = PurePosixPath(normalized.lstrip("/")).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None

    matches: list[tuple[int, Path]] = []
    for offset in range(len(parts)):
        relative = Path(*parts[offset:])
        candidate = (root / relative).resolve()
        if _inside(root, candidate) and candidate.is_file():
            matches.append((len(relative.parts), candidate))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    best_length = matches[0][0]
    best = {candidate for length, candidate in matches if length == best_length}
    return next(iter(best)) if len(best) == 1 else None


def _frame_from_line(line: str, source_root: Path | None) -> dict[str, Any] | None:
    location = SOURCE_LOCATION.search(line)
    if location is None:
        return None
    resolved = resolve_source_path(location.group("path"), source_root)
    if resolved is None:
        return None
    root = source_root.resolve() if source_root is not None else None
    if root is None:
        return None
    prefix = FRAME_PREFIX.search(line)
    function = FRAME_FUNCTION.search(line)
    return {
        "index": int(prefix.group("index")) if prefix else None,
        "file": resolved.relative_to(root).as_posix(),
        "line": int(location.group("line")),
        "column": int(location.group("column")) if location.group("column") else None,
        "function": function.group("function") if function else None,
    }


def _source_excerpt(
    frame: dict[str, Any] | None,
    source_root: Path | None,
    config: RepairContextConfig,
) -> dict[str, Any] | None:
    if frame is None or source_root is None:
        return None
    candidate = (source_root.resolve() / str(frame["file"])).resolve()
    if not _inside(source_root.resolve(), candidate) or not candidate.is_file():
        return None
    try:
        lines = candidate.read_text(errors="replace").splitlines()
    except OSError:
        return None
    target_line = int(frame["line"])
    if target_line < 1 or target_line > len(lines):
        return None
    radius = max(0, config.source_context_lines)
    start = max(1, target_line - radius)
    end = min(len(lines), target_line + radius)
    numbered = "\n".join(
        f"{line_number:>6}: {lines[line_number - 1]}"
        for line_number in range(start, end + 1)
    )
    return {
        "file": frame["file"],
        "target_line": target_line,
        "start_line": start,
        "end_line": end,
        "text": sanitize_excerpt(numbered, config.max_source_chars),
    }


def parse_crash_log(
    value: str,
    *,
    source_root: Path | None,
    config: RepairContextConfig,
) -> dict[str, Any]:
    """Extract trustworthy, bounded crash facts without inferring a root cause."""
    bounded = sanitize_excerpt(value, config.max_log_chars)
    sanitizer_match = SANITIZER_ERROR.search(bounded)
    runtime_match = RUNTIME_ERROR.search(bounded)
    access_match = ACCESS.search(bounded)
    summary_match = SUMMARY.search(bounded)

    frames: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str | None]] = set()
    for line in bounded.splitlines():
        frame = _frame_from_line(line, source_root)
        if frame is None:
            continue
        identity = (frame["file"], frame["line"], frame["function"])
        if identity in seen:
            continue
        seen.add(identity)
        frames.append(frame)
        if len(frames) >= config.max_frames:
            break

    best_frame = frames[0] if frames else None
    failure = "unknown"
    if sanitizer_match and sanitizer_match.group("failure"):
        failure = sanitizer_match.group("failure").strip()
    elif runtime_match:
        failure = runtime_match.group("failure").strip()

    sanitizer = "unknown"
    if sanitizer_match:
        sanitizer = sanitizer_match.group("sanitizer")
    elif runtime_match:
        sanitizer = "UndefinedBehaviorSanitizer"
    result: dict[str, Any] = {
        "sanitizer": sanitizer,
        "failure": failure,
        "summary": summary_match.group("summary").strip() if summary_match else None,
        "project_frames": frames,
        "best_project_frame": best_frame,
        "source_excerpt": _source_excerpt(best_frame, source_root, config),
    }
    if access_match:
        result["access"] = {
            "operation": access_match.group("operation").upper(),
            "size": int(access_match.group("size")),
        }
    return result


def build_repair_context(
    povs: Sequence[Path],
    reproduction: GateResult,
    *,
    source_root: Path | None,
    source_status: dict[str, Any],
    config: RepairContextConfig,
) -> dict[str, Any]:
    responses = reproduction.details.get("responses", [])
    if not isinstance(responses, list):
        responses = []
    entries: list[dict[str, Any]] = []
    for index, pov in enumerate(povs):
        response = responses[index] if index < len(responses) and isinstance(responses[index], dict) else {}
        stdout = str(response.get("stdout", ""))
        stderr = str(response.get("stderr", ""))
        entries.append(
            {
                "name": pov.name,
                "sha256": _sha256(pov),
                "process_returncode": response.get("process_returncode"),
                "retcode": response.get("retcode"),
                "crash": parse_crash_log(
                    f"{stdout}\n{stderr}",
                    source_root=source_root,
                    config=config,
                ),
            }
        )
    return {
        "schema_version": 1,
        "warning": (
            "Crash locations are steering evidence, not proof of root cause. "
            "Confirm the source condition and rely on build, PoV replay, and functional tests."
        ),
        "reproduction": {
            "passed": reproduction.passed,
            "reason": reproduction.reason,
        },
        "source": source_status,
        "povs": entries,
    }


def write_repair_context(path: Path, context: dict[str, Any]) -> None:
    """Atomically persist a repair packet readable by the agent and evaluator."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(context, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
