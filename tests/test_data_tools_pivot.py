import unittest
from data_tools.pivot import *

class PivotTests(unittest.TestCase):
    def test_sparse_aggregation(self):
        rows=[{"region":"n","month":1,"sales":2},
              {"region":"n","month":1,"sales":3},
              {"region":"s","month":2,"sales":4}]
        self.assertEqual(pivot_sum(rows,index="region",column="month",value="sales"),
                         {"n":{1:5.0},"s":{2:4.0}})

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            pivot_sum([{"i":1,"c":2,"v":float("nan")}],index="i",column="c",value="v")
