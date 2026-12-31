"""Compute population/sample moments without retaining observations."""
import math
from dataclasses import dataclass

@dataclass
class OnlineMoments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("observation must be finite")
        n = self.count + 1
        delta = value - self.mean
        mean = self.mean + delta / n
        m2 = self.m2 + delta * (value - mean)
        if not math.isfinite(mean) or not math.isfinite(m2):
            raise OverflowError("moments exceed float range")
        self.count, self.mean, self.m2 = n, mean, m2
        return self

    def merge(self, other):
        """Combine independent summaries, including empty partitions."""
        if not other.count:
            return self
        if not self.count:
            self.count, self.mean, self.m2 = other.count, other.mean, other.m2
            return self
        n = self.count + other.count
        delta = other.mean - self.mean
        mean = self.mean + delta * (other.count / n)
        m2 = self.m2 + other.m2 + delta * delta * (self.count * other.count / n)
        if not math.isfinite(mean) or not math.isfinite(m2):
            raise OverflowError("moments exceed float range")
        self.count, self.mean, self.m2 = n, mean, m2
        return self

    def variance(self, *, sample=False):
        denominator = self.count - int(sample)
        if denominator <= 0:
            raise ValueError("insufficient observations")
        return max(0.0, self.m2 / denominator)
