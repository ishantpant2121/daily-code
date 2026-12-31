"""Weighted means for groups, returning None when a group has no mass."""
import math

def grouped_weighted_mean(rows, *, group, value, weight):
    accum = {}
    for row in rows:
        x,w = float(row[value]),float(row[weight])
        if not math.isfinite(x) or not math.isfinite(w) or w < 0:
            raise ValueError("values and nonnegative weights must be finite")
        old_mean, old_weight = accum.get(row[group],(0.0,0.0))
        total = old_weight + w
        if not math.isfinite(total):
            raise OverflowError("weight total exceeds float range")
        mean = (old_mean * (old_weight/total) + x * (w/total)) if total else 0.0
        accum[row[group]] = mean,total
    return {g: mean if w else None for g,(mean,w) in accum.items()}
