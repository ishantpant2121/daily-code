import unittest
from data_tools.pairwise_missing import *

class PairwiseTests(unittest.TestCase):
    def test_deletion_and_symmetry(self):
        matrix=pairwise_correlation({"a":[1,None,3,4],"b":[2,5,6,None],"c":[1,1,1,1]})
        self.assertEqual(matrix["a"]["b"][0],2)
        self.assertAlmostEqual(matrix["a"]["b"][1],1)
        self.assertEqual(matrix["a"]["b"],matrix["b"]["a"])
        self.assertEqual(matrix["a"]["c"],(3,None))

    def test_bad_columns(self):
        with self.assertRaises(ValueError): pairwise_correlation({"a":[1],"b":[]})
