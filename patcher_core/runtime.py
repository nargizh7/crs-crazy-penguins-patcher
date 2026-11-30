"""Orchestration for isolated generation, verification, retry, and submission."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .candidates import wait_for_candidate
from .evidence import EvidenceStore, GateResult, sanitize_excerpt
from .health import ModelHealth, classify_agent_status
from .limits import BudgetExpired, Deadline, RunCancelled
from .policy import PolicyConfig, validate_patch
from .promotion import SubmitOnce, promote

logger = logging.getLogger("patcher.runtime")
from .repair_context import (
    RepairContextConfig,
    build_repair_context,
    write_repair_context,
)
from .verifier import VerificationConfig, Verifier


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _patterns(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(part.strip() for part in os.environ.get(name, default).split(",") if part.strip())


@dataclass(frozen=True)
class RuntimeConfig:
    run_budget_seconds: int = 6600
    agent_attempt_seconds: int = 600
    cheap_attempt_seconds: int = 600
    verification_reserve_seconds: int = 600
    verification_reserve_multiplier_percent: int = 125
    context_source_timeout_seconds: int = 120
    context_log_chars: int = 12_000
    context_source_lines: int = 20
    context_max_source_chars: int = 16_000
    max_attempts: int = 3
    candidate_wait_seconds: int = 2
    allow_no_pov: bool = False
    # Pre-flight model canary: before the attempt loop, probe each distinct model
    # once with a short timeout so a dead model is skipped instead of burning a
    # full generation attempt on a silent hang. Fail-safe: a probe error never
    # marks a model dead. Disable with PATCHER_MODEL_CANARY=false.
    model_canary: bool = True
    probe_seconds: int = 60
    # Ordered models to rotate across generation attempts. Patches are the
    # dominant scoring term, so a single model is a single point of failure: if
    # it refuses, rate-limits, or repeatedly produces failing patches, the next
    # attempt should try a different one. Empty -> no --model override (Claude
    # Code uses its ANTHROPIC_MODEL env default), preserving legacy behaviour.
    models: tuple[str, ...] = ()
    policy: PolicyConfig = PolicyConfig()
    verification: VerificationConfig = VerificationConfig()

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        denied = _patterns("PATCHER_DENIED_PATHS", ".git/**,.aixcc/**")
        return cls(
            run_budget_seconds=_env_int("PATCHER_RUN_BUDGET_SECONDS", 6600),
            agent_attempt_seconds=_env_int("PATCHER_AGENT_ATTEMPT_SECONDS", 600),
            cheap_attempt_seconds=_env_int("PATCHER_CHEAP_ATTEMPT_SECONDS", 600),
            verification_reserve_seconds=_env_int("PATCHER_VERIFICATION_RESERVE_SECONDS", 600),
            verification_reserve_multiplier_percent=_env_int(
                "PATCHER_VERIFICATION_RESERVE_MULTIPLIER_PERCENT", 125
            ),
            context_source_timeout_seconds=_env_int("PATCHER_CONTEXT_SOURCE_TIMEOUT_SECONDS", 120),
            context_log_chars=_env_int("PATCHER_CONTEXT_LOG_CHARS", 12_000),
            context_source_lines=_env_int("PATCHER_CONTEXT_SOURCE_LINES", 20),
            context_max_source_chars=_env_int("PATCHER_CONTEXT_MAX_SOURCE_CHARS", 16_000),
            max_attempts=_env_int("PATCHER_MAX_ATTEMPTS", 3),
            candidate_wait_seconds=_env_int("PATCHER_CANDIDATE_WAIT_SECONDS", 2),
            models=_patterns("PATCHER_MODELS"),
            model_canary=os.environ.get("PATCHER_MODEL_CANARY", "true").lower() in {"1", "true", "yes"},
            probe_seconds=_env_int("PATCHER_PROBE_SECONDS", 60),
            allow_no_pov=os.environ.get("PATCHER_ALLOW_NO_POV", "false").lower() in {"1", "true", "yes"},
            policy=PolicyConfig(
                max_patch_bytes=_env_int("PATCHER_MAX_PATCH_BYTES", 4 * 1024 * 1024),
                max_changed_files=_env_int("PATCHER_MAX_CHANGED_FILES", 128),
                max_changed_lines=_env_int("PATCHER_MAX_CHANGED_LINES", 20_000),
                allowed_paths=_patterns("PATCHER_ALLOWED_PATHS"),
                denied_paths=denied,
            ),
            verification=VerificationConfig(
                build_timeout_seconds=_env_int("PATCHER_BUILD_TIMEOUT_SECONDS", 1800),
                pov_timeout_seconds=_env_int("PATCHER_POV_TIMEOUT_SECONDS", 300),
                test_timeout_seconds=_env_int("PATCHER_TEST_TIMEOUT_SECONDS", 1800),
            ),
        )


class GatedRuntime:
    def __init__(
        self,
        *,
        crs,
        patch_data_type,
        agent,
        source_dir: Path,
        work_dir: Path,
        patches_dir: Path,
        pov_dir: Path,
        bug_candidate_dir: Path,
        diff_dir: Path,
        seed_dir: Path,
        harness: str,
        language: str,
        sanitizer: str,
        config: RuntimeConfig,
        reset_source: Callable[[Path], None],
        model_probe: Callable[..., str] | None = None,
    ) -> None:
        self.crs = crs
        self.patch_data_type = patch_data_type
        self.agent = agent
        self.source_dir = source_dir
        self.work_dir = work_dir
        self.patches_dir = patches_dir
        self.pov_dir = pov_dir
        self.bug_candidate_dir = bug_candidate_dir
        self.diff_dir = diff_dir
        self.seed_dir = seed_dir
        self.harness = harness
        self.language = language
        self.sanitizer = sanitizer
        self.config = config
        self.reset_source = reset_source
        self.model_probe = model_probe
        self.model_health = ModelHealth()
        self.deadline = Deadline(config.run_budget_seconds)
        self.evidence = EvidenceStore(work_dir / "patch-evidence")
        self.verifier = Verifier(
            root=work_dir / "patch-evidence" / "verification",
            harness=harness,
            deadline=self.deadline,
            config=config.verification,
        )
        self.submit_once = SubmitOnce()
        self._observed_verification_pass_seconds = 0.0

    def _inputs(self, directory: Path, *, nonempty: bool = False) -> list[Path]:
        files = sorted(path for path in directory.rglob("*") if path.is_file() and not path.name.startswith("."))
        if nonempty:
            files = [path for path in files if path.read_bytes().strip()]
        return files

    def _download_source(
        self,
        destination: Path,
        *,
        timeout_seconds: float,
    ) -> tuple[Path | None, GateResult]:
        command = ["libCRS", "download-source", "target-source", str(destination)]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=self.deadline.timeout(timeout_seconds),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return None, GateResult("source", False, f"clean source download failed: {error}", {})
        details = {
            "command": command,
            "returncode": result.returncode,
            "stdout": sanitize_excerpt(result.stdout.decode(errors="replace")),
            "stderr": sanitize_excerpt(result.stderr.decode(errors="replace")),
        }
        if result.returncode != 0 or not destination.is_dir():
            return None, GateResult("source", False, "clean source download failed", details)
        return destination, GateResult("source", True, "clean target source downloaded", details)

    def _download_clean_source(self, attempt_root: Path) -> tuple[Path | None, GateResult]:
        return self._download_source(
            attempt_root / "policy-source",
            timeout_seconds=300,
        )

    def _prepare_repair_context(
        self,
        *,
        attempt_root: Path,
        agent_work_dir: Path,
        povs: list[Path],
        reproduction: GateResult,
    ) -> tuple[Path, Path | None]:
        clean_source, source_result = self._download_source(
            # Keep the deterministic preparation destination separate from the
            # agent's fallback ``clean-src`` path. If preparation times out and
            # leaves a partial directory, the agent can still download a fresh
            # copy without colliding with it.
            agent_work_dir / "prepared-clean-src",
            timeout_seconds=self.config.context_source_timeout_seconds,
        )
        source_status: dict[str, object] = {
            "available": clean_source is not None,
            "reason": source_result.reason,
            "path": str(clean_source) if clean_source is not None else None,
        }
        context = build_repair_context(
            povs,
            reproduction,
            source_root=clean_source,
            source_status=source_status,
            config=RepairContextConfig(
                max_log_chars=self.config.context_log_chars,
                source_context_lines=self.config.context_source_lines,
                max_source_chars=self.config.context_max_source_chars,
            ),
        )
        context_path = attempt_root / "repair-context.json"
        write_repair_context(context_path, context)
        return context_path, clean_source

    @staticmethod
    def _verification_elapsed(result: GateResult) -> float:
        def response_elapsed(value: object) -> float:
            if not isinstance(value, dict):
                return 0.0
            elapsed = value.get("elapsed_seconds", 0.0)
            return float(elapsed) if isinstance(elapsed, (int, float)) else 0.0

        total = response_elapsed(result.details.get("build"))
        povs = result.details.get("povs", [])
        if isinstance(povs, list):
            total += sum(response_elapsed(item) for item in povs)
        total += response_elapsed(result.details.get("tests"))
        return total

    def _observe_verification(self, result: GateResult) -> None:
        self._observed_verification_pass_seconds = max(
            self._observed_verification_pass_seconds,
            self._verification_elapsed(result),
        )

    def _verification_reserve(self) -> float:
        observed = (
            self._observed_verification_pass_seconds
            * 2
            * self.config.verification_reserve_multiplier_percent
            / 100
        )
        return max(float(self.config.verification_reserve_seconds), math.ceil(observed))

    def _agent_kwargs(
        self,
        candidate_dir: Path,
        agent_work_dir: Path,
        feedback_path: Path | None,
        attempt: int = 1,
        repair_context_path: Path | None = None,
        clean_source_dir: Path | None = None,
    ) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "source_dir": self.source_dir,
            "pov_dir": self.pov_dir,
            "bug_candidate_dir": self.bug_candidate_dir,
            "diff_dir": self.diff_dir,
            "seed_dir": self.seed_dir,
            "harness": self.harness,
            "patches_dir": candidate_dir,
            "work_dir": agent_work_dir,
        }
        model = self._model_for_attempt(attempt)
        attempt_limit = self.config.agent_attempt_seconds
        if attempt == 1 and len(self.config.models) > 1:
            attempt_limit = min(attempt_limit, self.config.cheap_attempt_seconds)
        optional = {
            "language": self.language,
            "sanitizer": self.sanitizer,
            "timeout_seconds": self.deadline.timeout(
                attempt_limit,
                reserve_seconds=self._verification_reserve(),
            ),
            "retry_feedback_path": feedback_path,
            "cancel_event": self.deadline.cancel_event,
            "repair_context_path": repair_context_path,
            "clean_source_dir": clean_source_dir,
        }
        if model:
            # Attempt 1 is the cheap probe; all later attempts stay on the last
            # configured escalation model rather than wrapping back to cheap.
            optional["model"] = model
        signature = inspect.signature(self.agent.run)
        required = {"pov_dir", "bug_candidate_dir", "diff_dir", "seed_dir", "patches_dir"}
        missing = sorted(required - set(signature.parameters))
        if missing:
            raise TypeError(f"Agent.run is missing required parameters: {missing}")
        for key, value in optional.items():
            if key in signature.parameters:
                kwargs[key] = value
        return kwargs

    def _model_for_attempt(self, attempt: int) -> str | None:
        models = self.config.models
        if not models:
            return None
        # Skip models the canary or a prior attempt marked unreachable so a dead
        # model never consumes a generation attempt. If every model is cooling,
        # degrade to the one closest to recovering (never stop the run).
        pool = self.model_health.healthy_models(models) or [self.model_health.soonest_retry(models)]
        return pool[min(attempt - 1, len(pool) - 1)]

    def _read_agent_status(self, agent_work_dir: Path) -> dict:
        path = agent_work_dir / "state" / "agent-result.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError, TypeError):
            return {}

    def _record_attempt_health(self, model: str | None, agent_work_dir: Path, produced: bool) -> str:
        """Classify an attempt's outcome and update model health. Returns the outcome."""
        status = {**self._read_agent_status(agent_work_dir), "produced": produced}
        had_usage = bool((self._attempt_usage(agent_work_dir) or {}).get("fresh_tokens"))
        outcome = classify_agent_status(status, had_usage=had_usage)
        self.model_health.record(model, outcome)
        return outcome

    def _run_model_canary(self) -> None:
        """Probe each distinct model once (short timeout) and cool the dead ones.

        Fail-safe: a probe that raises or returns no verdict leaves the model
        healthy. Probes stop early when too little budget remains, so the canary
        can never eat into the verification reserve.
        """
        if not (self.config.model_canary and self.model_probe and len(set(self.config.models)) > 1):
            return
        probed: set[str] = set()
        for model in self.config.models:
            if model in probed:
                continue
            probed.add(model)
            if self.deadline.remaining <= self._verification_reserve() + self.config.probe_seconds:
                logger.info("Skipping model canary for remaining models: budget reserved for repair")
                break
            try:
                verdict = self.model_probe(
                    model,
                    timeout_seconds=min(self.config.probe_seconds, self.deadline.remaining),
                    cancel_event=self.deadline.cancel_event,
                )
            except Exception as error:  # noqa: BLE001 - probe failure must never block work
                logger.warning("Model canary probe errored for %s (treating as healthy): %s", model, error)
                verdict = ""
            if verdict:
                self.model_health.record(model, verdict)
            logger.info("Model canary: %s -> %s", model, verdict or "healthy")

    @staticmethod
    def _attempt_usage(agent_work_dir: Path) -> dict[str, object]:
        path=agent_work_dir/"state"/"model_usage.jsonl"
        try:
            records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            record=records[-1] if records else {}
            return {key:record.get(key) for key in ("model","fresh_tokens","cache_read_tokens",
                "cache_write_tokens","reported_cost","success")}
        except (OSError,ValueError,TypeError):
            return {}

    def cancel(self) -> None:
        self.deadline.cancel()

    @staticmethod
    def _reason_code(result: GateResult) -> str:
        if result.stage == "generation":
            return "no_candidate" if "no stable" in result.reason else "generation_failed"
        return {
            "source": "source_unavailable", "policy": "policy_rejected",
            "build": "build_failed", "pov": "pov_not_neutralized",
            "tests": "functional_tests_failed", "verification": "verification_failed",
        }.get(result.stage, f"{result.stage}_failed")

    def _write_feedback(self, attempt_root: Path, result: GateResult, candidate=None) -> Path:
        path = attempt_root / "retry-feedback.json"
        payload=result.to_dict();payload["reason_code"]=self._reason_code(result)
        if candidate is not None:
            payload["candidate"]={"path":str(candidate.path),"sha256":candidate.sha256,
                "size":candidate.size}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        return path

    def run(self) -> bool:
        povs = self._inputs(self.pov_dir)
        inputs = {
            "povs": [str(path) for path in povs],
            "bug_candidates": [str(path) for path in self._inputs(self.bug_candidate_dir)],
            "diffs": [str(path) for path in self._inputs(self.diff_dir, nonempty=True)],
            "seeds": [str(path) for path in self._inputs(self.seed_dir)],
        }
        self.evidence.transition("collecting", inputs=inputs)
        if not povs and not self.config.allow_no_pov:
            self.evidence.transition("unresolved", reason="no PoV input and PATCHER_ALLOW_NO_POV is false")
            return False
        try:
            reproduction: GateResult | None = None
            if povs:
                self.evidence.transition("reproducing", pov_count=len(povs))
                reproduction = self.verifier.reproduce(povs)
                self.evidence.transition("reproducing", result=reproduction.to_dict())
                if not reproduction.passed:
                    self.evidence.transition("unresolved", reason=reproduction.reason)
                    return False

            feedback_path: Path | None = None
            last_result = GateResult("generation", False, "no attempts completed", {})
            self._run_model_canary()
            for attempt in range(1, self.config.max_attempts + 1):
                self.deadline.check()
                verification_reserve = self._verification_reserve()
                if self.deadline.remaining <= verification_reserve:
                    raise BudgetExpired("insufficient budget for another generation and verification cycle")
                attempt_model = self._model_for_attempt(attempt)
                attempt_root = self.work_dir / "patch-attempts" / f"attempt-{attempt}"
                candidate_dir = attempt_root / "candidates"
                agent_work_dir = attempt_root / "agent"
                candidate_dir.mkdir(parents=True, exist_ok=False)
                agent_work_dir.mkdir(parents=True, exist_ok=False)
                self.reset_source(self.source_dir)
                repair_context_path: Path | None = None
                clean_source_dir: Path | None = None
                if reproduction is not None:
                    repair_context_path, clean_source_dir = self._prepare_repair_context(
                        attempt_root=attempt_root,
                        agent_work_dir=agent_work_dir,
                        povs=povs,
                        reproduction=reproduction,
                    )
                self.evidence.transition(
                    "generating",
                    attempt=attempt,
                    model=attempt_model,
                    model_tier="cheap" if attempt == 1 and len(self.config.models)>1 else "escalation",
                    candidate_dir=str(candidate_dir),
                    repair_context=str(repair_context_path) if repair_context_path else None,
                    verification_reserve_seconds=verification_reserve,
                )
                generation_started=time.monotonic()
                produced = bool(
                    self.agent.run(
                        **self._agent_kwargs(
                            candidate_dir,
                            agent_work_dir,
                            feedback_path,
                            attempt,
                            repair_context_path,
                            clean_source_dir,
                        )
                    )
                )
                generation_elapsed=round(time.monotonic()-generation_started,3)
                self.evidence.transition("generating",attempt=attempt,produced=produced,
                    generation_elapsed_seconds=generation_elapsed,
                    model=attempt_model,
                    model_usage=self._attempt_usage(agent_work_dir))
                # Update model health from this attempt so a model that refused,
                # rate-limited, errored, or silently hung is skipped next time.
                self._record_attempt_health(attempt_model, agent_work_dir, produced)
                try:
                    self.reset_source(self.source_dir)
                except Exception as error:
                    last_result = GateResult(
                        "source",
                        False,
                        f"failed to restore launcher source after agent attempt: {error}",
                        {},
                    )
                    self.evidence.transition("validating", attempt=attempt, result=last_result.to_dict(),
                        reason_code=self._reason_code(last_result))
                    feedback_path = self._write_feedback(attempt_root, last_result)
                    continue
                candidate_error = ""
                try:
                    candidate = wait_for_candidate(
                        candidate_dir,
                        max_bytes=self.config.policy.max_patch_bytes,
                        timeout_seconds=min(self.config.candidate_wait_seconds, self.deadline.remaining),
                    )
                except ValueError as error:
                    candidate = None
                    candidate_error = str(error)
                if candidate is None:
                    last_result = GateResult(
                        "generation",
                        False,
                        candidate_error or "agent produced no stable patch candidate",
                        {"agent_reported_success": produced},
                    )
                    self.evidence.transition("validating", attempt=attempt, result=last_result.to_dict(),
                        reason_code=self._reason_code(last_result))
                    feedback_path = self._write_feedback(attempt_root, last_result)
                    continue

                self.evidence.transition("validating", attempt=attempt, sha256=candidate.sha256, size=candidate.size)
                clean_source, source_result = self._download_clean_source(attempt_root)
                if clean_source is None:
                    last_result = source_result
                else:
                    last_result = validate_patch(
                        candidate,
                        clean_source,
                        self.config.policy,
                        timeout_seconds=self.deadline.timeout(60),
                    )
                self.evidence.transition("validating", attempt=attempt, result=last_result.to_dict(),
                    reason_code=None if last_result.passed else self._reason_code(last_result))
                if not last_result.passed:
                    feedback_path = self._write_feedback(attempt_root, last_result, candidate)
                    continue

                first = self.verifier.verify(candidate, povs, f"attempt-{attempt}-first")
                self._observe_verification(first)
                self.evidence.transition("validating", attempt=attempt, result=first.to_dict(),
                    reason_code=None if first.passed else self._reason_code(first))
                if not first.passed:
                    last_result = first
                    feedback_path = self._write_feedback(attempt_root, first, candidate)
                    continue
                final = self.verifier.verify(candidate, povs, f"attempt-{attempt}-final")
                self._observe_verification(final)
                self.evidence.transition("validating", attempt=attempt, result=final.to_dict(),
                    reason_code=None if final.passed else self._reason_code(final))
                if not final.passed:
                    last_result = final
                    feedback_path = self._write_feedback(attempt_root, final, candidate)
                    continue

                self.deadline.check()
                self.evidence.transition("verified", attempt=attempt, sha256=candidate.sha256,
                    accepted_model=attempt_model)
                promoted = promote(candidate, self.patches_dir)
                self.evidence.transition("promoted", attempt=attempt, path=str(promoted), sha256=candidate.sha256)
                self.deadline.check()
                self.submit_once.submit(self.crs.submit, self.patch_data_type, promoted)
                self.evidence.transition("submitted", attempt=attempt, path=str(promoted), sha256=candidate.sha256)
                return True

            self.evidence.transition("rejected", reason=last_result.reason, result=last_result.to_dict())
            return False
        except BudgetExpired as error:
            self.evidence.transition("timed_out", reason=str(error))
            return False
        except RunCancelled as error:
            self.evidence.transition("cancelled", reason=str(error))
            return False
        except Exception as error:
            self.evidence.transition(
                "rejected",
                reason=f"unhandled gated runtime failure: {type(error).__name__}: {error}",
            )
            return False
