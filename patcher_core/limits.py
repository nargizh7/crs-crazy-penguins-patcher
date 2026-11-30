"""Shared time-budget and cancellation controls."""

from __future__ import annotations

import threading
import time


class BudgetExpired(RuntimeError):
    """Raised when the run no longer has enough time for an operation."""


class RunCancelled(RuntimeError):
    """Raised when cancellation was requested."""


class Deadline:
    def __init__(
        self,
        total_seconds: float,
        *,
        clock=time.monotonic,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if total_seconds <= 0:
            raise ValueError("total_seconds must be positive")
        self._clock = clock
        self._end = clock() + total_seconds
        self._cancel_event = cancel_event or threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def expired(self) -> bool:
        return self.remaining <= 0

    @property
    def remaining(self) -> float:
        return max(0.0, self._end - self._clock())

    def timeout(self, requested_seconds: float, *, reserve_seconds: float = 0) -> float:
        self.check()
        available = self.remaining - reserve_seconds
        if available <= 0:
            raise BudgetExpired("run budget exhausted")
        return max(0.001, min(float(requested_seconds), available))

    def check(self) -> None:
        if self.cancelled:
            raise RunCancelled("run cancelled")
        if self.expired:
            raise BudgetExpired("run budget exhausted")
