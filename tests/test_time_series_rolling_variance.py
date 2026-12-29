import statistics
import unittest
from time_series import rolling_variance

class RollingVarianceTests(unittest.TestCase):
    def test_matches_standard_library(self):
        data=[3,1,9,6,10,4]
        self.assertEqual(rolling_variance(data,3),[statistics.pvariance(data[i:i+3]) for i in range(4)])
        self.assertEqual(rolling_variance(data,3,sample=True),[statistics.variance(data[i:i+3]) for i in range(4)])
        self.assertEqual(rolling_variance([1e308,1e308],2),[0])
    def test_overflow_and_invalid_sample_width(self):
        with self.assertRaises(ValueError):
            rolling_variance([-1e308,1e308],2)
        with self.assertRaises(ValueError):
            rolling_variance([1],1,sample=True)
