"""Finite lag differences; useful as a simple stationary-series transform."""
from collections import deque
import math

def difference(values, lag=1):
    if type(lag) is not int or lag < 1:
        raise ValueError("lag must be positive")
    history = deque()
    result = []
    for raw in values:
        current = float(raw)
        if not math.isfinite(current):
            raise ValueError("values must be finite")
        if len(history) == lag:
            delta = current - history.popleft()
            if not math.isfinite(delta):
                raise OverflowError("difference exceeds float range")
            result.append(delta)
        history.append(current)
    return result
