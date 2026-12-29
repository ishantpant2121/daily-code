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
