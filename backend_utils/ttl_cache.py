"""An in-process bounded cache with lazy expiry and LRU eviction."""
from collections import OrderedDict
from threading import Lock
import math
import time

class TTLCache:
    def __init__(self, capacity: int, ttl: float, *, clock=time.monotonic):
        if type(capacity) is not int or capacity < 1 or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid cache capacity or TTL")
        self._capacity, self._ttl, self._clock = capacity, ttl, clock
        self._entries = OrderedDict()
        self._lock = Lock()

    def _now(self):
        now = self._clock()
        if not math.isfinite(now):
            raise ValueError("cache clock must be finite")
        return now

    def _purge(self, now):
        for key in list(self._entries):
            if self._entries[key][0] <= now:
                del self._entries[key]

    def put(self, key, value, *, ttl: float | None = None):
        """Store a value, optionally overriding the default lifetime."""
        duration = self._ttl if ttl is None else ttl
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("TTL must be finite and positive")
        with self._lock:
            now = self._now()
            expires = now + duration
            if not math.isfinite(expires) or expires <= now:
                raise ValueError("cache expiration must be finite and later than now")
            self._purge(now)
            self._entries[key] = (expires, value)
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def get(self, key, default=None):
        with self._lock:
            self._purge(self._now())
            if key not in self._entries: return default
            self._entries.move_to_end(key)
            return self._entries[key][1]

    def get_with_ttl(self, key):
        """Return (value, remaining seconds), or None when absent/expired.

        Like get(), reading a live entry updates its LRU position.
        """
        with self._lock:
            now = self._now()
            self._purge(now)
            if key not in self._entries:
                return None
            expires, value = self._entries[key]
            self._entries.move_to_end(key)
            return value, expires - now

    def __len__(self):
        with self._lock:
            self._purge(self._now())
            return len(self._entries)

    def invalidate(self, key) -> bool:
        """Remove a live entry; expired or missing entries return False."""
        with self._lock:
            self._purge(self._now())
            if key not in self._entries:
                return False
            del self._entries[key]
            return True

    def clear(self) -> None:
        """Discard all entries, including those not yet lazily expired."""
        with self._lock:
            self._entries.clear()
