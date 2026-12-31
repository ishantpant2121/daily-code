import unittest
from data_tools.differencing import *

class DifferenceTests(unittest.TestCase):
    def test_lags(self):
        self.assertEqual(difference(iter([1,4,2,8])),[3,-2,6])
        self.assertEqual(difference([1,4,2,8],2),[1,4])
        self.assertEqual(difference([1],2),[])

    def test_overflow(self):
        with self.assertRaises(ValueError): difference([],0)
        with self.assertRaises(OverflowError): difference([-1e308,1e308])
