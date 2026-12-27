import unittest
from statistics_utils import median_absolute_deviation

class MADTests(unittest.TestCase):
    def test_outliers_and_even_length(self):
        self.assertEqual(median_absolute_deviation(iter([1,1,2,2,1000])),1)
        self.assertEqual(median_absolute_deviation([1,2,3,4]),1)
        self.assertEqual(median_absolute_deviation([-1e308,1e308,1e308]),0)
        self.assertEqual(median_absolute_deviation([-1e308,1e308]),1e308)
    def test_invalid(self):
        for sample in ([],[False],[float("inf")]):
            with self.assertRaises(ValueError):
                median_absolute_deviation(sample)
