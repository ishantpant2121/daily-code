import unittest
from time_series import autocorrelation

class AutocorrelationTests(unittest.TestCase):
    def test_known_series_and_scale(self):
        self.assertEqual(autocorrelation([1,-1,1,-1],1),-.75)
        self.assertEqual(autocorrelation([1e308,-1e308,1e308,-1e308],1),-.75)
        self.assertEqual(autocorrelation([1,2,3],0),1)
    def test_undefined(self):
        for data,lag in (([1,1],1),([1,2],2),([1],0),([1,2],-1)):
            with self.assertRaises(ValueError):
                autocorrelation(data,lag)
