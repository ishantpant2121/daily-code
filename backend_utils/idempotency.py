"""Coordinate duplicate requests inside one process; not a durable distributed store."""
from dataclasses import dataclass
import hashlib
import math
from threading import Lock
import time
from typing import Any, Callable


class IdempotencyConflict(ValueError):
    """The same key refers to a different request body."""


class IdempotencyInProgress(RuntimeError):
    """A matching request is still being processed."""


class IdempotencyCapacity(RuntimeError):
    """All retained keys are still pending or inside their retry window."""


@dataclass
class _Entry:
    digest: bytes
    deadline: float
    pending: bool = True
    result: Any = None


class IdempotencyStore:
    """Retain results for a window measured from initial acceptance.

    Scope keys to a user and operation. Callers must treat cached results as
    immutable. A process restart loses all state; durable side effects need
    transactionally stored idempotency records in the owning database.
    """
    def __init__(self, capacity: int, ttl: float, *, clock=time.monotonic):
        if type(capacity) is not int or capacity < 1 or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid idempotency limits")
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        self._lock = Lock()
        self._entries: dict[str, _Entry] = {}

    def execute(self, key: str, body: bytes, operation: Callable[[], Any]):
        if not isinstance(key, str) or not 1 <= len(key) <= 256 or not isinstance(body, bytes):
            raise ValueError("invalid idempotency input")
        digest = hashlib.sha256(body).digest()
        with self._lock:
            now = self._clock()
            deadline = now + self._ttl
            if not math.isfinite(now) or not math.isfinite(deadline) or deadline <= now:
                raise ValueError("invalid clock")
            for stored_key in list(self._entries):
                entry = self._entries[stored_key]
                if not entry.pending and entry.deadline <= now:
                    del self._entries[stored_key]
            entry = self._entries.get(key)
            if entry is not None:
                if digest != entry.digest:
                    raise IdempotencyConflict("idempotency key has a different payload")
                if entry.pending:
                    raise IdempotencyInProgress("idempotency request is in progress")
                return entry.result
            if len(self._entries) >= self._capacity:
                raise IdempotencyCapacity("idempotency capacity reached")
            entry = _Entry(digest, deadline)
            self._entries[key] = entry
        try:
            result = operation()
        except BaseException:
            # Failed operations are retryable only when their side effects are
            # rolled back; the operation remains responsible for this guarantee.
            with self._lock:
                del self._entries[key]
            raise
        with self._lock:
            entry.result = result
            entry.pending = False
        return result
