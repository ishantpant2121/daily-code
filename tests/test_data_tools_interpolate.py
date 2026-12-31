import unittest
from data_tools.interpolate import *

class InterpolateTests(unittest.TestCase):
    def test_internal_and_edges(self):
        self.assertEqual(interpolate_internal([None,0,None,None,6,None]),
                         [None,0.0,2.0,4.0,6.0,None])
        self.assertEqual(interpolate_internal([None,None]),[None,None])

    def test_invalid(self):
        with self.assertRaises(ValueError): interpolate_internal([float("inf")])
