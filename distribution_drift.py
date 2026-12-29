"""Dependency-free empirical distribution drift measures."""
from math import isfinite
from numbers import Real


def _sample(values):
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("samples must contain finite real numbers")
        try:
            value = float(value)
        except OverflowError:
            raise ValueError("samples must contain finite real numbers") from None
        if not isfinite(value):
            raise ValueError("samples must contain finite real numbers")
        result.append(value)
    if not result:
        raise ValueError("samples must not be empty")
    return sorted(result)


def ks_distance(reference, observed):
    """Maximum absolute empirical CDF difference; not a p-value."""
    a, b = _sample(reference), _sample(observed)
    i = j = 0
    maximum = 0
    while i < len(a) or j < len(b):
        x = min(a[i] if i < len(a) else float("inf"),
                b[j] if j < len(b) else float("inf"))
        while i < len(a) and a[i] == x:
            i += 1
        while j < len(b) and b[j] == x:
            j += 1
        maximum = max(maximum, abs(i * len(b) - j * len(a)))
    return maximum / (len(a) * len(b))


def wasserstein_distance(reference, observed):
    """One-dimensional Wasserstein-1 distance in the original sample units."""
    from fractions import Fraction
    a,b = _sample(reference),_sample(observed)
    i=j=0
    previous=min(a[0],b[0])
    area=Fraction(0)
    denominator=len(a)*len(b)
    while i<len(a) or j<len(b):
        x=min(a[i] if i<len(a) else float("inf"),
              b[j] if j<len(b) else float("inf"))
        area += (Fraction(x)-Fraction(previous))*abs(i*len(b)-j*len(a))
        while i<len(a) and a[i]==x:
            i+=1
        while j<len(b) and b[j]==x:
            j+=1
        previous=x
    try:
        return float(area/denominator)
    except OverflowError:
        raise ValueError("distance exceeds finite floating-point range") from None
