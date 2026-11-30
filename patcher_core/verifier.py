"""Fail-closed libCRS verification of patch candidates."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .candidates import Candidate, sha256_file
from .evidence import GateResult, sanitize_excerpt
from .limits import Deadline


SANITIZER_FAILURE = re.compile(
    r"AddressSanitizer|UndefinedBehaviorSanitizer|MemorySanitizer|runtime error:|SUMMARY: .*Sanitizer",
    re.IGNORECASE,
)
NO_TEST_SUITE = re.compile(
    r"no (?:project )?test(?: suite|\.sh)|test\.sh (?:does not exist|not found|missing)|skipp(?:ed|ing).*tests",
    re.IGNORECASE,
)
RESPONSE_LOG_LIMIT = 12_000


@dataclass(frozen=True)
class VerificationConfig:
    build_timeout_seconds: float = 1800
    pov_timeout_seconds: float = 300
    test_timeout_seconds: float = 1800


@dataclass(frozen=True)
class Response:
    command: tuple[str, ...]
    response_dir: Path
    process_returncode: int
    retcode: int | None
    rebuild_id: str | None
    stdout: str
    stderr: str
    elapsed_seconds: float

    def details(self) -> dict[str, object]:
        return {
            "command": list(self.command),
            "response_dir": str(self.response_dir),
            "process_returncode": self.process_returncode,
            "retcode": self.retcode,
            "rebuild_id": self.rebuild_id,
            "stdout": sanitize_excerpt(self.stdout, RESPONSE_LOG_LIMIT),
            "stderr": sanitize_excerpt(self.stderr, RESPONSE_LOG_LIMIT),
            "elapsed_seconds": round(self.elapsed_seconds, 6),
        }


Runner = Callable[[Sequence[str], float], subprocess.CompletedProcess[bytes]]


def _default_runner(command: Sequence[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(list(command), capture_output=True, timeout=timeout)


def _read_optional(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _parse_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _returncodes_agree(response: Response) -> bool:
    """Return whether libCRS propagated the recorded operation status.

    ``libCRS run-pov`` intentionally exits with the harness exit code. A
    crashing PoV therefore has a non-zero client return code even when the
    request completed successfully.
    """
    return (
        response.retcode is not None
        and response.process_returncode == response.retcode % 256
    )


class Verifier:
    def __init__(
        self,
        *,
        root: Path,
        harness: str,
        deadline: Deadline,
        config: VerificationConfig,
        runner: Runner = _default_runner,
    ) -> None:
        self.root = root
        self.harness = harness
        self.deadline = deadline
        self.config = config
        self.runner = runner

    def _invoke(
        self,
        command: list[str],
        response_dir: Path,
        timeout_seconds: float,
    ) -> Response:
        self.deadline.check()
        response_dir.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        try:
            process = self.runner(command, self.deadline.timeout(timeout_seconds))
            process_returncode = process.returncode
            command_stdout = (process.stdout or b"").decode(errors="replace")
            command_stderr = (process.stderr or b"").decode(errors="replace")
        except subprocess.TimeoutExpired as error:
            process_returncode = 124
            command_stdout = (error.stdout or b"").decode(errors="replace")
            command_stderr = (error.stderr or b"").decode(errors="replace")
        stdout = _read_optional(response_dir / "stdout.log") or command_stdout
        stderr = _read_optional(response_dir / "stderr.log") or command_stderr
        rebuild_id = _read_optional(response_dir / "rebuild_id").strip() or None
        return Response(
            command=tuple(command),
            response_dir=response_dir,
            process_returncode=process_returncode,
            retcode=_parse_int(response_dir / "retcode"),
            rebuild_id=rebuild_id,
            stdout=stdout,
            stderr=stderr,
            elapsed_seconds=max(0.0, time.monotonic() - started),
        )

    def reproduce(self, povs: Sequence[Path]) -> GateResult:
        responses = []
        for index, pov in enumerate(povs):
            response_dir = self.root / "reproduction" / f"pov-{index}"
            command = [
                "libCRS", "run-pov", str(pov), str(response_dir),
                "--harness", self.harness,
            ]
            response = self._invoke(command, response_dir, self.config.pov_timeout_seconds)
            responses.append(response.details())
            if not _returncodes_agree(response):
                return GateResult("reproduction", False, "incomplete PoV reproduction result", {"responses": responses})
            if response.retcode == 0:
                return GateResult("reproduction", False, "PoV did not reproduce on the original build", {"responses": responses})
            combined = f"{response.stdout}\n{response.stderr}"
            if not SANITIZER_FAILURE.search(combined):
                return GateResult(
                    "reproduction",
                    False,
                    "PoV exited non-zero without a relevant sanitizer crash",
                    {"responses": responses},
                )
        return GateResult("reproduction", True, "all PoVs reproduce on the original build", {"responses": responses})

    def verify(self, candidate: Candidate, povs: Sequence[Path], pass_name: str) -> GateResult:
        if sha256_file(candidate.path) != candidate.sha256:
            return GateResult("mutation", False, "candidate mutated before verification", {})
        pass_root = self.root / pass_name
        build_dir = pass_root / "build"
        build = self._invoke(
            ["libCRS", "apply-patch-build", str(candidate.path), str(build_dir)],
            build_dir,
            self.config.build_timeout_seconds,
        )
        details: dict[str, object] = {"build": build.details(), "povs": []}
        if not _returncodes_agree(build) or build.retcode != 0 or not build.rebuild_id:
            return GateResult("build", False, "patch build failed or produced no rebuild ID", details)

        pov_results: list[dict[str, object]] = []
        details["povs"] = pov_results
        for index, pov in enumerate(povs):
            response_dir = pass_root / f"pov-{index}"
            response = self._invoke(
                [
                    "libCRS", "run-pov", str(pov), str(response_dir),
                    "--harness", self.harness, "--rebuild-id", build.rebuild_id,
                ],
                response_dir,
                self.config.pov_timeout_seconds,
            )
            pov_results.append(response.details())
            combined = f"{response.stdout}\n{response.stderr}"
            if not _returncodes_agree(response):
                return GateResult("pov", False, f"incomplete replay result for PoV {pov.name}", details)
            if response.retcode != 0:
                return GateResult("pov", False, f"patched build failed PoV {pov.name}", details)
            if SANITIZER_FAILURE.search(combined):
                return GateResult("pov", False, f"sanitizer failure remained for PoV {pov.name}", details)

        test_dir = pass_root / "tests"
        tests = self._invoke(
            ["libCRS", "apply-patch-test", str(candidate.path), str(test_dir)],
            test_dir,
            self.config.test_timeout_seconds,
        )
        details["tests"] = tests.details()
        combined_tests = f"{tests.stdout}\n{tests.stderr}"
        if tests.retcode is None and not NO_TEST_SUITE.search(combined_tests):
            return GateResult("tests", False, "test result did not contain a retcode", details)
        if tests.retcode is not None and not _returncodes_agree(tests):
            return GateResult("tests", False, "incomplete test command result", details)
        if tests.retcode is None and tests.process_returncode != 0:
            return GateResult("tests", False, "test command failed", details)
        if tests.retcode not in (None, 0):
            return GateResult("tests", False, "functional tests failed", details)
        details["test_status"] = "skipped_no_suite" if tests.retcode is None else "passed"

        if sha256_file(candidate.path) != candidate.sha256:
            return GateResult("mutation", False, "candidate mutated during verification", details)
        return GateResult("verification", True, f"{pass_name} verification passed", details)
