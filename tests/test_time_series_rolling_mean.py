import unittest
from time_series import rolling_mean

class RollingMeanTests(unittest.TestCase):
    def test_windows_and_extreme_cancellation(self):
        self.assertEqual(rolling_mean(iter([1,2,3,4]),2),[1.5,2.5,3.5])
        self.assertEqual(rolling_mean([1e308,1e308,-1e308],2),[1e308,0])
        self.assertEqual(rolling_mean([1],2),[])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            rolling_mean([1,float("nan")],2)
