import unittest
from algorithm_tools.sorted_median import *

class SortedMedianTests(unittest.TestCase):
    def test_exhaustive_small(self):
        from itertools import combinations_with_replacement
        from statistics import median
        sequences=[s for n in range(4) for s in combinations_with_replacement(range(4),n)]
        for a in sequences:
            for b in sequences:
                if a or b:
                    self.assertEqual(median_sorted_sequences(a,b),median(a+b))

    def test_empty(self):
        with self.assertRaises(ValueError): median_sorted_sequences([],[])
        self.assertEqual(median_sorted_sequences([1e308],[1e308]),1e308)
