"""Retry explicitly selected transient exceptions with capped backoff."""
import math
import time
from typing import Callable, TypeVar
T = TypeVar("T")

def retry(operation: Callable[[], T], *, exceptions: tuple[type[Exception], ...],
          attempts: int = 3, initial_delay: float = .2, max_delay: float = 5,
          sleep: Callable[[float], None] = time.sleep,
          budget: float | None = None, clock: Callable[[], float] = time.monotonic) -> T:
    """Retry within a scheduling budget; operations themselves need their own timeout."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (initial_delay, max_delay)):
        raise ValueError("delays must be finite and nonnegative")
    if not exceptions or any(not isinstance(x, type) or not issubclass(x, Exception) for x in exceptions):
        raise ValueError("exceptions must contain Exception subclasses")
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        raise ValueError("budget must be finite and nonnegative")
    start = clock() if budget is not None else 0.0
    if not math.isfinite(start):
        raise ValueError("clock must be finite")
    last = start
    delay = min(initial_delay, max_delay)
    for attempt in range(attempts):
        try:
            return operation()
        except exceptions:
            if attempt + 1 == attempts:
                raise
            if budget is not None:
                now = clock()
                if not math.isfinite(now) or now < last:
                    raise ValueError("clock must be finite and monotonic")
                if now - start + delay >= budget:
                    raise
                last = now
            sleep(delay)
            if budget is not None:
                now = clock()
                if not math.isfinite(now) or now < last:
                    raise ValueError("clock must be finite and monotonic")
                if now - start >= budget:
                    raise
                last = now
            delay = min(max_delay, delay * 2)
    raise AssertionError("unreachable")
