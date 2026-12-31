"""Monotone queues keep only candidates for full-window extrema."""
from collections import deque
import math

def rolling_extrema(values, width):
    if type(width) is not int or width <= 0:
        raise ValueError("width must be positive")
    low, high, output = deque(), deque(), []
    for i, raw in enumerate(values):
        x = float(raw)
        if not math.isfinite(x):
            raise ValueError("values must be finite")
        for q in (low, high):
            while q and q[0][0] <= i-width:
                q.popleft()
        while low and low[-1][1] >= x:
            low.pop()
        while high and high[-1][1] <= x:
            high.pop()
        low.append((i,x))
        high.append((i,x))
        if i+1 >= width:
            output.append((low[0][1],high[0][1]))
    return output
