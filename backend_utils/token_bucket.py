"""Single-process token bucket; use a shared store for distributed limits."""
import math
import time
from threading import Lock

class TokenBucket:
    def __init__(self, capacity: float, rate: float, *, clock=time.monotonic):
        if not all(math.isfinite(x) and x > 0 for x in (capacity, rate)):
            raise ValueError("capacity and rate must be finite and positive")
        self.capacity, self.rate = capacity, rate
        self._clock, self._lock = clock, Lock()
        initial_time = clock()
        if not math.isfinite(initial_time):
            raise ValueError("clock must be finite and monotonic")
        self._tokens, self._last = capacity, initial_time

    def acquire(self, amount: float = 1) -> tuple[bool, float]:
        """Return permission and seconds until enough tokens are available."""
        if not math.isfinite(amount) or not 0 < amount <= self.capacity:
            raise ValueError("invalid token amount")
        with self._lock:
            now = self._clock()
            if not math.isfinite(now) or now < self._last:
                raise ValueError("clock must be finite and monotonic")
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
            self._last = now
            if self._tokens >= amount:
                self._tokens -= amount
                return True, 0.0
            return False, (amount - self._tokens) / self.rate
