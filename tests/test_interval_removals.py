import unittest
from itertools import combinations
from greedy import minimum_interval_removals


class IntervalRemovalTests(unittest.TestCase):
    def test_against_exhaustive_reference(self):
        pool = [(a, b) for a in range(4) for b in range(a + 1, 5)]
        for size in range(5):
            for intervals in combinations(pool, size):
                best = 0
                for k in range(size + 1):
                    for subset in combinations(intervals, k):
                        ordered = sorted(subset)
                        if all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])):
                            best = max(best, k)
                self.assertEqual(minimum_interval_removals(iter(intervals)), size - best)

    def test_duplicates_and_invalid(self):
        self.assertEqual(minimum_interval_removals([(1, 2)] * 3), 2)
        with self.assertRaises(ValueError):
            minimum_interval_removals([(2, 1)])
