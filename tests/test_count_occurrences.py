import unittest
from itertools import combinations_with_replacement
from searching import count_occurrences


class CountOccurrencesTests(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(8):
            for values in combinations_with_replacement(range(4), n):
                for target in range(-1, 5):
                    self.assertEqual(count_occurrences(values, target), values.count(target))

    def test_virtual_range(self):
        self.assertEqual(count_occurrences(range(10**9), 123), 1)
        self.assertEqual(count_occurrences(range(10**9), -1), 0)
