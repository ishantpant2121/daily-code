"""Exact rolling median with O(width) insertion/removal and O(width) memory."""
import math
from bisect import bisect_left, insort
from collections import deque

def rolling_median(values, width):
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer")
    ordered, window, result = [], deque(), []
    for raw in values:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("values must be finite")
        insort(ordered, value)
        window.append(value)
        if len(window) > width:
            ordered.pop(bisect_left(ordered, window.popleft()))
        if len(window) == width:
            mid = width // 2
            result.append(ordered[mid] if width % 2 else
                          ordered[mid-1] / 2 + ordered[mid] / 2)
    return result
