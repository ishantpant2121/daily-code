import unittest
from bisect import bisect_right
from itertools import combinations_with_replacement
from searching import upper_bound


class UpperBoundTests(unittest.TestCase):
    def test_against_standard_library(self):
        for length in range(7):
            for values in combinations_with_replacement(range(4), length):
                for target in range(-1, 5):
                    self.assertEqual(upper_bound(values, target), bisect_right(values, target))
