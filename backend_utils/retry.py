"""Retry explicitly selected transient exceptions with capped backoff."""
import math
import time
from typing import Callable, TypeVar
T = TypeVar("T")

def retry(operation: Callable[[], T], *, exceptions: tuple[type[Exception], ...],
          attempts: int = 3, initial_delay: float = .2, max_delay: float = 5,
          sleep: Callable[[float], None] = time.sleep) -> T:
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (initial_delay, max_delay)):
        raise ValueError("delays must be finite and nonnegative")
    if not exceptions or any(not isinstance(x, type) or not issubclass(x, Exception) for x in exceptions):
        raise ValueError("exceptions must contain Exception subclasses")
    delay = min(initial_delay, max_delay)
    for attempt in range(attempts):
        try:
            return operation()
        except exceptions:
            if attempt + 1 == attempts:
                raise
            sleep(delay)
            delay = min(max_delay, delay * 2)
    raise AssertionError("unreachable")
