import unittest
from data_tools.missing_runs import *

class MissingRunTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(missing_runs(iter([None,2,None,None,4,None])),[(0,1),(2,4),(5,6)])
        self.assertEqual(missing_runs([]),[])
        self.assertEqual(missing_runs([None,None]),[(0,2)])

    def test_custom_missing(self):
        self.assertEqual(missing_runs([0,-1,-1,5],is_missing=lambda x:x==-1),[(1,3)])
