"""Sparse fixed-width count/sum bins; negative timestamps use floor division."""
import math

def resample_sum(events, width, *, origin=0):
    if type(width) is not int or width <= 0 or type(origin) is not int:
        raise ValueError("width must be positive and origin must be an integer")
    bins = {}
    for timestamp, raw in events:
        if type(timestamp) is not int:
            raise ValueError("timestamps must be integers")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("measure must be finite")
        key = origin + ((timestamp - origin) // width) * width
        count, total = bins.get(key, (0, 0.0))
        total += value
        if not math.isfinite(total):
            raise OverflowError("bucket sum exceeds float range")
        bins[key] = count + 1, total
    return dict(sorted(bins.items()))
