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

    def _purge(self, now):
        for key in list(self._entries):
            if self._entries[key][0] <= now:
                del self._entries[key]

    def put(self, key, value):
        with self._lock:
            now = self._clock()
            self._purge(now)
            self._entries[key] = (now + self._ttl, value)
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def get(self, key, default=None):
        with self._lock:
            self._purge(self._clock())
            if key not in self._entries: return default
            self._entries.move_to_end(key)
            return self._entries[key][1]

    def __len__(self):
        with self._lock:
            self._purge(self._clock())
            return len(self._entries)
