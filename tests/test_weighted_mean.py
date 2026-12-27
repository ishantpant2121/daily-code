import unittest
from statistics_utils import weighted_mean

class WeightedMeanTests(unittest.TestCase):
    def test_iterators_and_extreme_values(self):
        self.assertAlmostEqual(weighted_mean(iter([1,3]),iter([1,3])),2.5)
        self.assertEqual(weighted_mean([1e308,1e308],[1e308,1e308]),1e308)
        self.assertAlmostEqual(weighted_mean([1e308,0],[1e-200,1e200])/1e-92,1.0)
    def test_invalid_weights(self):
        for values,weights in (([1],[0]),([1],[-1]),([1,2],[1]),([1],[float("nan")])):
            with self.assertRaises(ValueError):
                weighted_mean(values,weights)
