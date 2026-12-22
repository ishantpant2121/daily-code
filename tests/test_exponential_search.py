import unittest
from itertools import combinations_with_replacement
from searching import exponential_search


class ExponentialSearchTests(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(8):
            for values in combinations_with_replacement(range(4), n):
                for target in range(-1, 5):
                    expected = values.index(target) if target in values else -1
                    self.assertEqual(exponential_search(values, target), expected)

    def test_large_virtual_sequence(self):
        self.assertEqual(exponential_search(range(10**9), 17), 17)
        self.assertEqual(exponential_search(range(10**9), 10**9), -1)
