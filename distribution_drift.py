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


def _category_counts(values):
    from collections import Counter
    counts=Counter()
    for value in values:
        if value != value:
            raise ValueError("non-reflexive category labels are not supported")
        try:
            counts[value]+=1
        except TypeError:
            raise ValueError("categories must be hashable") from None
    if not counts:
        raise ValueError("samples must not be empty")
    return counts


def categorical_total_variation(reference, observed):
    """Half the L1 distance of empirical categorical probabilities, in [0,1]."""
    a,b=_category_counts(reference),_category_counts(observed)
    n,m=sum(a.values()),sum(b.values())
    return sum(abs(a[k]*m-b[k]*n) for k in a.keys()|b.keys())/(2*n*m)


def categorical_js_divergence(reference, observed):
    """Base-2 Jensen-Shannon divergence of empirical categories, in [0,1]."""
    import math
    a,b=_category_counts(reference),_category_counts(observed)
    n,m=sum(a.values()),sum(b.values())
    terms=[]
    for key in a.keys()|b.keys():
        p,q=a[key]/n,b[key]/m
        middle=(p+q)/2
        if p:
            terms.append(p*math.log2(p/middle)/2)
        if q:
            terms.append(q*math.log2(q/middle)/2)
    return min(1.0,max(0.0,math.fsum(terms)))


def fixed_histogram(values, boundaries):
    """Count finite observations in bins split by strictly increasing cut points.

    Bins are (-inf,c0), [c0,c1), ..., [last,inf); the last bin is unbounded.
    """
    from bisect import bisect_right
    edges=list(boundaries)
    converted=[]
    for edge in edges:
        if isinstance(edge,bool) or not isinstance(edge,Real):
            raise ValueError("boundaries must be finite real numbers")
        try:
            edge=float(edge)
        except OverflowError:
            raise ValueError("boundaries must be finite real numbers") from None
        if not isfinite(edge) or (converted and edge<=converted[-1]):
            raise ValueError("boundaries must be strictly increasing finite numbers")
        converted.append(edge)
    counts=[0]*(len(converted)+1)
    for value in _sample(values):
        counts[bisect_right(converted,value)]+=1
    return counts


def population_stability_index(reference, observed, boundaries, *, pseudocount=0.5):
    """Compute smoothed PSI on common fixed histogram bins (natural logarithm).

    A positive additive pseudocount avoids zero-probability singularities.
    """
    import math
    if (isinstance(pseudocount,bool) or not isinstance(pseudocount,Real)
            or not 0 < pseudocount <= 1e12):
        raise ValueError("pseudocount must be positive and at most 1e12")
    alpha=float(pseudocount)
    if not isfinite(alpha) or alpha<=0:
        raise ValueError("invalid pseudocount")
    boundaries=list(boundaries)
    a,b=fixed_histogram(reference,boundaries),fixed_histogram(observed,boundaries)
    # Calculate log probabilities without underflowing tiny pseudocounts.
    den_a=sum(a)+len(a)*alpha
    den_b=sum(b)+len(b)*alpha
    terms=[]
    for x,y in zip(a,b):
        px,py=(x+alpha)/den_a,(y+alpha)/den_b
        log_ratio=math.log(x+alpha)-math.log(den_a)-math.log(y+alpha)+math.log(den_b)
        terms.append((px-py)*log_ratio)
    return max(0.0,math.fsum(terms))


def quantile_shifts(reference, observed, quantiles=(0.1,0.5,0.9)):
    """Return observed-minus-reference empirical linear quantiles."""
    from statistics_utils import quantile
    a,b=_sample(reference),_sample(observed)
    result={}
    for value in quantiles:
        if isinstance(value,bool) or not isinstance(value,Real) or not 0<=value<=1:
            raise ValueError("quantiles must be between zero and one")
        q=float(value)
        delta=quantile(b,q)-quantile(a,q)
        if not isfinite(delta):
            raise ValueError("quantile shift exceeds finite floating-point range")
        result[q]=delta
    if not result:
        raise ValueError("at least one quantile is required")
    return result


def missing_rate(values):
    """Fraction of None or real NaN entries; do not treat zero as missing."""
    count=missing=0
    for value in values:
        count+=1
        if value is None or (isinstance(value,Real) and value!=value):
            missing+=1
    if not count:
        raise ValueError("sample must not be empty")
    return missing/count


def missing_rate_shift(reference, observed):
    """Signed observed-minus-reference missing-rate difference."""
    return missing_rate(observed)-missing_rate(reference)
