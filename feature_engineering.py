"""Dependency-free feature transformations."""

import math
from collections import Counter
from bisect import bisect_right
from numbers import Real

class FrequencyEncoder:
    """Learn relative category counts from training data only."""
    def fit(self, values):
        counts = Counter(values)
        total = sum(counts.values())
        if not total:
            raise ValueError("training data is empty")
        self.frequencies_ = {k: v / total for k, v in counts.items()}
        return self

    def transform(self, values):
        if not hasattr(self, "frequencies_"):
            raise ValueError("encoder is not fitted")
        return [self.frequencies_.get(v, 0.0) for v in values]

    def fit_transform(self, values):
        values = list(values)
        return self.fit(values).transform(values)


class OrderedCategoryEncoder:
    """Encode categories according to a user-provided order."""
    def __init__(self, categories, *, unknown_value=-1):
        categories = list(categories)
        if not categories or len(set(categories)) != len(categories):
            raise ValueError("categories must be nonempty and unique")
        if type(unknown_value) is not int or 0 <= unknown_value < len(categories):
            raise ValueError("unknown value overlaps indices")
        self.indices_ = {v: i for i, v in enumerate(categories)}
        self.unknown_value = unknown_value

    def transform(self, values):
        return [self.indices_.get(v, self.unknown_value) for v in values]


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected finite real number")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError("expected finite real number") from None
    if not math.isfinite(number):
        raise ValueError("expected finite real number")
    return number


def cyclic_encode(values, period, *, origin=0):
    """Return sine and cosine coordinates for a periodic feature."""
    period, origin = _finite(period), _finite(origin)
    if period <= 0:
        raise ValueError("period must be positive")
    result = []
    for value in values:
        phase = ((_finite(value) % period - origin % period) % period) / period
        angle = math.tau * phase
        result.append((math.sin(angle), math.cos(angle)))
    return result


def bin_numeric(values, cut_points):
    """Assign left-closed intervals; equality enters the upper bin."""
    cuts = [_finite(v) for v in cut_points]
    if any(a >= b for a,b in zip(cuts,cuts[1:])):
        raise ValueError("cut points must be strictly increasing")
    return [bisect_right(cuts, _finite(v)) for v in values]


def missing_indicators(rows):
    """Mark None and floating NaN as missing without treating zero as missing."""
    result = []
    width = None
    for row in rows:
        row = list(row)
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError("rows must have equal width")
        result.append([int(v is None or (isinstance(v,float) and math.isnan(v))) for v in row])
    return result
