"""Inverse weighted empirical CDF (not interpolated quantiles)."""
import math

def weighted_quantile(values, weights, q):
    if not 0 <= q <= 1:
        raise ValueError("q must be between zero and one")
    samples, mass = list(values), list(weights)
    if len(samples) != len(mass):
        raise ValueError("values and weights must have equal length")
    pairs = []
    for raw_x, raw_w in zip(samples,mass):
        x, w = float(raw_x), float(raw_w)
        if not math.isfinite(x) or not math.isfinite(w) or w < 0:
            raise ValueError("values and nonnegative weights must be finite")
        if w:
            pairs.append((x,w))
    if not pairs:
        raise ValueError("positive total weight required")
    pairs.sort()
    if q == 0:
        return pairs[0][0]
    if q == 1:
        return pairs[-1][0]
    total = math.fsum(w for _,w in pairs)
    threshold = q * total
    cumulative = 0.0
    for x,w in pairs:
        cumulative += w
        if cumulative >= threshold:
            return x
    return pairs[-1][0]
