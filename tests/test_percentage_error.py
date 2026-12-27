import unittest
from regression_metrics import mean_absolute_percentage_error

class PercentageErrorTests(unittest.TestCase):
    def test_fraction_negative_targets_and_extremes(self):
        self.assertAlmostEqual(mean_absolute_percentage_error([10,-20],[12,-15]),.225)
        self.assertEqual(mean_absolute_percentage_error([1e308],[-1e308]),2)
        self.assertEqual(mean_absolute_percentage_error([1],[1]),0)
    def test_zero_and_length_mismatch(self):
        for actual,predicted in (([0],[1]),([1,2],[1]),([],[])):
            with self.assertRaises(ValueError):
                mean_absolute_percentage_error(actual,predicted)
