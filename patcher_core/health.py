"""Model liveness tracking for the patcher's generation attempts.

This is the patcher's analog of the Finder's canary + health router, adapted to
a process-based agent:

* a short pre-flight PROBE marks a model dead before a full ~30-minute attempt
  is ever spent on it (the "how does it know to skip" signal), and
* each attempt's outcome updates the health map, so a model that dies mid-run is
  skipped by later attempts instead of being retried.

Every decision here is FAIL-SAFE. A model is only marked unhealthy on a
DEFINITIVE provider failure (connection/5xx, tool-protocol failure, rate limit,
or policy refusal) or a silent hang that produced no tokens. Any ambiguity --
an unknown model, a probe that raised, a slow-but-answering model -- leaves the
model healthy so the run tries it for real. Cooldowns are never permanent (they
always expire), so this layer can only save wasted time; it can never stop the
run.
"""
from __future__ import annotations

import re
import time

# Provider policy block (a refusal), reused from the Finder's vocabulary.
REFUSAL = re.compile(r"usage policy|cyber-related safeguards|acceptable use policy", re.I)
RATE_LIMIT = re.compile(r"\b429\b|rate.?limit|overloaded|temporarily unavailable", re.I)
# Gateway/upstream unreachable or 5xx: a dead proxy, wrong api_base, DNS failure.
ENDPOINT_DOWN = re.compile(
    r"\b5\d\d\b|internal ?server ?error|cannot connect to host|"
    r"name or service not known|connection refused|econnrefused|"
    r"bad gateway|service unavailable|failed to establish|inference gateway",
    re.I,
)
PROTOCOL_ERROR = re.compile(
    r"no tool output found for tool call|missing tool(?:_call)? result|"
    r"tool(?:_call)?_id.*(?:missing|mismatch|invalid)|insufficient tool messages",
    re.I,
)

# Outcomes that cool a model (unusable right now) vs. outcomes that leave it
# healthy (it answered, even if the patch was not accepted).
COOLING = {"endpoint_down", "protocol_error", "rate_limited", "refusal"}


def classify_error(text: str) -> str:
    """Map agent stderr/stdout text to a cooling class, or '' when none applies."""
    text = text or ""
    if REFUSAL.search(text):
        return "refusal"
    if RATE_LIMIT.search(text):
        return "rate_limited"
    if ENDPOINT_DOWN.search(text):
        return "endpoint_down"
    if PROTOCOL_ERROR.search(text):
        return "protocol_error"
    return ""


def classify_agent_status(status: dict, *, had_usage: bool) -> str:
    """Turn the agent's raw run facts into an attempt outcome.

    produced -> "produced"; a definitive provider failure in the logs -> its
    cooling class; a silent hang (timed out, not cancelled, no tokens) ->
    "endpoint_down"; anything else -> "no_patch" (the model answered but no
    acceptable patch, so it stays healthy).
    """
    if status.get("produced"):
        return "produced"
    error_class = classify_error(
        f"{status.get('stderr_tail', '')}\n{status.get('stdout_tail', '')}"
    )
    if error_class:
        return error_class
    if status.get("timed_out") and not status.get("cancelled") and not had_usage:
        # Killed at the wall-clock deadline having emitted nothing: the model
        # never responded, so later attempts should skip it.
        return "endpoint_down"
    return "no_patch"


class ModelHealth:
    """Per-model health with expiring cooldowns (never permanent)."""

    def __init__(self, *, clock=time.monotonic, failure_cooldown: float = 900,
                 rate_limit_cooldown: float = 120, refusal_cooldown: float = 1800):
        self._clock = clock
        self._failure = failure_cooldown
        self._rate = rate_limit_cooldown
        self._refusal = refusal_cooldown
        self._state: dict[str, dict] = {}
        self._strikes: dict[str, int] = {}

    def is_healthy(self, model) -> bool:
        entry = self._state.get(model)
        if entry is None:
            return True  # unknown model -> assume usable (fail-safe)
        if entry.get("healthy"):
            return True
        return self._clock() >= entry.get("retry_at", float("inf"))

    def record(self, model, outcome: str) -> None:
        if not model:
            return
        if outcome not in COOLING:
            self._strikes.pop(model, None)
            self._state[model] = {"healthy": True, "error_class": "", "retry_at": None}
            return
        self._strikes[model] = self._strikes.get(model, 0) + 1
        if outcome == "refusal":
            cooldown = self._refusal
        elif outcome == "rate_limited":
            cooldown = min(900, self._rate * 2 ** (self._strikes[model] - 1))
        else:
            cooldown = min(3600, self._failure * 2 ** (self._strikes[model] - 1))
        self._state[model] = {"healthy": False, "error_class": outcome,
                              "retry_at": self._clock() + cooldown}

    def healthy_models(self, models):
        return [model for model in models if self.is_healthy(model)]

    def soonest_retry(self, models):
        """The model closest to coming off cooldown; used only when none is healthy."""
        if not models:
            return None
        now = self._clock()

        def retry_at(model):
            entry = self._state.get(model)
            if not entry or entry.get("healthy"):
                return now
            return entry.get("retry_at", now)

        return min(models, key=retry_at)
