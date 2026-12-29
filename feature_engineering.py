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


def normalize_rows(rows, *, norm="l2"):
    """Scale nonzero rows to unit norm without overflowing on large values."""
    if norm not in ("l1","l2"):
        raise ValueError("norm must be l1 or l2")
    result = []
    width = None
    for row in rows:
        row = [_finite(v) for v in row]
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError("rows must have equal width")
        scale = max(map(abs,row),default=0)
        if not scale:
            result.append(row)
            continue
        scaled = [v / scale for v in row]
        denom = math.fsum(map(abs,scaled)) if norm == "l1" else math.sqrt(math.fsum(v*v for v in scaled))
        result.append([v / denom for v in scaled])
    return result


def categorical_crosses(rows, columns):
    """Create tuple-valued interactions from distinct selected columns."""
    columns = tuple(columns)
    if not columns or any(type(i) is not int or i < 0 for i in columns) or len(set(columns)) != len(columns):
        raise ValueError("columns must be distinct nonnegative integers")
    result = []
    for row in rows:
        row = list(row)
        if max(columns) >= len(row):
            raise ValueError("column index exceeds row width")
        crossed = tuple(row[i] for i in columns)
        hash(crossed)
        result.append(crossed)
    return result


class QuantileClipper:
    """Fit training quantiles and clip later observations to them."""
    def __init__(self, lower=.05, upper=.95):
        self.lower, self.upper = _finite(lower), _finite(upper)
        if not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("invalid quantile bounds")

    def fit(self, values):
        from statistics_utils import quantile
        values = [_finite(v) for v in values]
        self.bounds_ = (quantile(values,self.lower),quantile(values,self.upper))
        return self

    def transform(self, values):
        if not hasattr(self,"bounds_"):
            raise ValueError("clipper is not fitted")
        lower,upper = self.bounds_
        return [max(lower,min(upper,_finite(v))) for v in values]

    def fit_transform(self, values):
        values = list(values)
        return self.fit(values).transform(values)
