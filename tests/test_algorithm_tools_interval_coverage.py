import unittest
from algorithm_tools.interval_coverage import *

class CoverageTests(unittest.TestCase):
    def test_overlap_and_touching(self):
        self.assertEqual(coverage_histogram([(0,4),(2,6),(6,7),(3,3)]),{1:5,2:2})
        self.assertEqual(coverage_histogram([(-3,-1),(-2,0),(-2,0)]),{1:1,3:1,2:1})

    def test_invalid(self):
        with self.assertRaises(ValueError): coverage_histogram([(2,1)])
        self.assertEqual(coverage_histogram([]),{})
