"""Structural and path policy for unified diff candidates."""

from __future__ import annotations

import fnmatch
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .candidates import Candidate, sha256_file
from .evidence import GateResult, sanitize_excerpt


@dataclass(frozen=True)
class PolicyConfig:
    max_patch_bytes: int = 4 * 1024 * 1024
    max_changed_files: int = 128
    max_changed_lines: int = 20_000
    allowed_paths: tuple[str, ...] = ()
    denied_paths: tuple[str, ...] = (".git/**", ".aixcc/**")


def _is_allowed(path_text: str, config: PolicyConfig) -> bool:
    normalized = path_text.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or not normalized or ".." in path.parts:
        return False
    if path.parts[0] in {".git", ".aixcc"}:
        return False
    if any(fnmatch.fnmatchcase(normalized, pattern) for pattern in config.denied_paths):
        return False
    return not config.allowed_paths or any(
        fnmatch.fnmatchcase(normalized, pattern) for pattern in config.allowed_paths
    )


def _parse_numstat(raw: bytes) -> tuple[list[str], int]:
    paths: list[str] = []
    changed_lines = 0
    fields = raw.split(b"\0")
    index = 0
    while index < len(fields):
        field = fields[index]
        index += 1
        if not field:
            continue
        columns = field.split(b"\t", 2)
        if len(columns) != 3:
            raise ValueError("malformed git numstat output")
        added, deleted, path = columns
        if added == b"-" or deleted == b"-":
            raise ValueError("binary patches are not accepted")
        try:
            changed_lines += int(added) + int(deleted)
        except ValueError as error:
            raise ValueError("invalid line counts in patch") from error
        if path:
            paths.append(path.decode("utf-8", errors="strict"))
        else:
            if index + 1 >= len(fields):
                raise ValueError("malformed rename paths in patch")
            paths.extend(
                [
                    fields[index].decode("utf-8", errors="strict"),
                    fields[index + 1].decode("utf-8", errors="strict"),
                ]
            )
            index += 2
    return sorted(set(paths)), changed_lines


def _parse_diff_header_paths(raw: bytes) -> list[str]:
    """Collect both sides of git-style diff headers, including pure renames."""
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("patch headers must be UTF-8") from error
    paths: list[str] = []
    for line in text.splitlines():
        if not line.startswith("diff --git "):
            continue
        try:
            fields = shlex.split(line, posix=True)
        except ValueError as error:
            raise ValueError("malformed diff header") from error
        if len(fields) != 4 or fields[:2] != ["diff", "--git"]:
            raise ValueError("malformed diff header")
        for value, prefix in ((fields[2], "a/"), (fields[3], "b/")):
            if value == "/dev/null":
                continue
            paths.append(value[len(prefix):] if value.startswith(prefix) else value)
    return paths


def validate_patch(
    candidate: Candidate,
    source_dir: Path,
    config: PolicyConfig,
    *,
    timeout_seconds: float,
) -> GateResult:
    if candidate.size > config.max_patch_bytes:
        return GateResult("policy", False, "patch byte limit exceeded", {})
    if sha256_file(candidate.path) != candidate.sha256:
        return GateResult("policy", False, "candidate mutated before policy check", {})
    data = candidate.path.read_bytes()
    if b"GIT binary patch" in data or b"Binary files " in data:
        return GateResult("policy", False, "binary patches are not accepted", {})
    try:
        numstat = subprocess.run(
            ["git", "apply", "--numstat", "-z", str(candidate.path)],
            cwd=source_dir,
            capture_output=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return GateResult("policy", False, f"could not parse patch: {error}", {})
    if numstat.returncode != 0:
        return GateResult(
            "policy",
            False,
            "git rejected malformed patch",
            {"stderr": sanitize_excerpt(numstat.stderr.decode(errors="replace"))},
        )
    try:
        paths, changed_lines = _parse_numstat(numstat.stdout)
        paths = sorted(set(paths + _parse_diff_header_paths(data)))
    except (UnicodeDecodeError, ValueError) as error:
        return GateResult("policy", False, str(error), {})
    if not paths:
        return GateResult("policy", False, "patch changes no regular paths", {})
    if len(paths) > config.max_changed_files:
        return GateResult("policy", False, "changed-file limit exceeded", {"paths": paths})
    if changed_lines > config.max_changed_lines:
        return GateResult("policy", False, "changed-line limit exceeded", {"changed_lines": changed_lines})
    denied = [path for path in paths if not _is_allowed(path, config)]
    if denied:
        return GateResult("policy", False, "patch contains disallowed paths", {"paths": denied})
    try:
        check = subprocess.run(
            ["git", "apply", "--check", str(candidate.path)],
            cwd=source_dir,
            capture_output=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return GateResult("policy", False, f"git apply check failed: {error}", {})
    if check.returncode != 0:
        return GateResult(
            "policy",
            False,
            "patch does not apply to clean target source",
            {"stderr": sanitize_excerpt(check.stderr.decode(errors="replace"))},
        )
    return GateResult(
        "policy",
        True,
        "patch structure and paths accepted",
        {"paths": paths, "changed_lines": changed_lines, "sha256": candidate.sha256},
    )
