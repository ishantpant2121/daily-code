import unittest
from data_tools.dense_rank import *

class DenseRankTests(unittest.TestCase):
    def test_ties_and_groups(self):
        rows=[{"g":"a","s":5},{"g":"a","s":8},{"g":"b","s":1},{"g":"a","s":8}]
        self.assertEqual(grouped_dense_rank(rows,group="g",score="s"),[2,1,1,1])
        self.assertEqual(grouped_dense_rank(rows,group="g",score="s",descending=False),[1,2,1,2])

    def test_empty_and_invalid(self):
        self.assertEqual(grouped_dense_rank([],group="g",score="s"),[])
        with self.assertRaises(ValueError):
            grouped_dense_rank([{"g":1,"s":float("nan")}],group="g",score="s")
