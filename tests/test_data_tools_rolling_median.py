import unittest
from data_tools.rolling_median import *

class RollingMedianTests(unittest.TestCase):
    def test_windows_and_duplicates(self):
        self.assertEqual(rolling_median(iter([5,1,1,9,2]),3),[1,1,2])
        self.assertEqual(rolling_median([2,4,8],2),[3,6])

    def test_short_and_invalid(self):
        self.assertEqual(rolling_median([1],2),[])
        with self.assertRaises(ValueError): rolling_median([],0)
        with self.assertRaises(ValueError): rolling_median([float("inf")],1)
