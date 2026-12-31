import unittest
from data_tools.weighted_quantile import *

class WeightedQuantileTests(unittest.TestCase):
    def test_mass_and_endpoints(self):
        self.assertEqual(weighted_quantile([10,1,5],[1,0,8],0),5)
        self.assertEqual(weighted_quantile([10,1,5],[1,0,8],0.8),5)
        self.assertEqual(weighted_quantile([10,1,5],[1,0,8],1),10)

    def test_bad_inputs(self):
        for args in [([1],[0],.5),([1],[],.5),([1],[-1],.5),([1],[1],1.1)]:
            with self.assertRaises(ValueError): weighted_quantile(*args)
