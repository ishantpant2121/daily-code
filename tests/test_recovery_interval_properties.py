"""Differential checks for greedy interval scheduling and merging."""
import itertools
import random
import unittest

from greedy import activity_selection, merge_intervals


class IntervalProperties(unittest.TestCase):
    def test_schedule_matches_exhaustive_optimum(self):
        rng = random.Random(41)
        for _ in range(80):
            intervals = [(s, s + rng.randrange(1, 5))
                         for s in (rng.randrange(8) for _ in range(7))]
            optimum = 0
            for size in range(len(intervals) + 1):
                for subset in itertools.combinations(intervals, size):
                    ordered = sorted(subset)
                    if all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])):
                        optimum = max(optimum, size)
            result = activity_selection(iter(intervals))
            self.assertEqual(len(result), optimum)
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(result, result[1:])))

    def test_merge_preserves_integer_coverage_and_is_idempotent(self):
        rng = random.Random(42)
        for _ in range(100):
            intervals = [(s, s + rng.randrange(6))
                         for s in (rng.randrange(-8, 9) for _ in range(12))]
            original = intervals.copy()
            result = merge_intervals(iter(intervals))
            coverage = lambda xs: {p for a, b in xs for p in range(2*a, 2*b+1)}
            self.assertEqual(coverage(result), coverage(intervals))
            self.assertEqual(merge_intervals(result), result)
            self.assertTrue(all(a[1] < b[0] for a, b in zip(result, result[1:])))
            self.assertEqual(intervals, original)
