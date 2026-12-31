import unittest
from data_tools.resample import *

class ResampleTests(unittest.TestCase):
    def test_boundaries_and_unsorted_records(self):
        self.assertEqual(resample_sum([(10,4),(-1,2),(9,3),(0,5)],10),
                         {-10:(1,2.0),0:(2,8.0),10:(1,4.0)})
        self.assertEqual(resample_sum([(4,1)],3,origin=2),{2:(1,1.0)})

    def test_invalid(self):
        with self.assertRaises(ValueError): resample_sum([],0)
        with self.assertRaises(ValueError): resample_sum([(1.5,2)],2)
