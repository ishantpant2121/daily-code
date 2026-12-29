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
