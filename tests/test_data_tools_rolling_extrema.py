import unittest
from data_tools.rolling_extrema import *

class ExtremaTests(unittest.TestCase):
    def test_matches_naive(self):
        values=[4,2,2,8,1,0,7]
        for w in range(1,9):
            expected=[(min(values[i:i+w]),max(values[i:i+w])) for i in range(len(values)-w+1)]
            self.assertEqual(rolling_extrema(iter(values),w),expected)

    def test_invalid(self):
        with self.assertRaises(ValueError): rolling_extrema([],0)
        with self.assertRaises(ValueError): rolling_extrema([float("nan")],1)
