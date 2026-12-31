import unittest
from data_tools.ecdf import *

class ECDFTests(unittest.TestCase):
    def test_ties_and_outside_range(self):
        cdf=EmpiricalCDF(iter([4,2,2,8]))
        self.assertEqual([cdf(x) for x in (1,2,5,8,9)],[0,.5,.75,1,1])
        self.assertEqual(cdf(float("inf")),1)

    def test_invalid(self):
        with self.assertRaises(ValueError): EmpiricalCDF([])
        with self.assertRaises(ValueError): EmpiricalCDF([float("nan")])
        with self.assertRaises(ValueError): EmpiricalCDF([1])(float("nan"))
