import unittest
from distribution_drift import quantile_shifts

class QuantileShiftTests(unittest.TestCase):
    def test_translation_and_sign(self):
        self.assertEqual(quantile_shifts([0,2,4],[2,4,6],[0,.5,1]),{0:2,.5:2,1:2})
        self.assertEqual(quantile_shifts([10],[3],[.5]),{.5:-7})
    def test_invalid(self):
        for q in ([],[True],[-.1],[float("nan")]):
            with self.assertRaises(ValueError):
                quantile_shifts([1],[2],q)
