"""Fit a finite sample once and query P(X <= x) by binary search."""
import math
from bisect import bisect_right

class EmpiricalCDF:
    def __init__(self, values):
        sample = tuple(sorted(float(x) for x in values))
        if not sample or not all(math.isfinite(x) for x in sample):
            raise ValueError("sample must be nonempty and finite")
        self._sample = sample

    def __call__(self, threshold):
        threshold = float(threshold)
        if math.isnan(threshold):
            raise ValueError("threshold cannot be NaN")
        return bisect_right(self._sample,threshold) / len(self._sample)
