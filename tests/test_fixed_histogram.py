import unittest
from distribution_drift import fixed_histogram

class HistogramTests(unittest.TestCase):
    def test_inclusive_boundaries_and_overflow(self):
        self.assertEqual(fixed_histogram([-2,0,1,2,100],iter([0,2])),[1,2,2])
        self.assertEqual(fixed_histogram([1,2],[]),[2])
    def test_invalid(self):
        for boundaries in ([1,1],[2,1],[float("inf")],[True]):
            with self.assertRaises(ValueError):
                fixed_histogram([1],boundaries)
