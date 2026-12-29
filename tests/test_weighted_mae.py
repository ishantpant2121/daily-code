import unittest
from regression_metrics import weighted_mean_absolute_error

class WeightedMAETests(unittest.TestCase):
    def test_weighted_result_and_extreme_error(self):
        self.assertEqual(weighted_mean_absolute_error([0,3],[1,6],[3,1]),1.5)
        self.assertEqual(weighted_mean_absolute_error([1e308,0],[-1e308,0],[1,1]),1e308)
        self.assertEqual(weighted_mean_absolute_error([0,1],[5,1],[0,1]),0)
    def test_invalid(self):
        for weights in ([0,0],[1],[-1,1],[True,1],[float("inf"),1]):
            with self.assertRaises(ValueError):
                weighted_mean_absolute_error([0,1],[1,2],weights)
