import unittest
from data_tools.asof_join import *

class AsofTests(unittest.TestCase):
    def test_no_future_and_group_isolation(self):
        left = [{"g":"a","t":4},{"g":"b","t":4},{"g":"a","t":1}]
        right = [{"g":"a","t":5},{"g":"a","t":3}]
        result = backward_asof(left,right,time="t",group="g")
        self.assertEqual([match for _,match in result],[right[1],None,None])
        self.assertIsNot(result[0][1],right[1])

    def test_duplicate_and_tolerance(self):
        refs=[{"t":1,"v":0},{"t":1,"v":1}]
        self.assertEqual(backward_asof([{"t":1}],refs,time="t")[0][1]["v"],1)
        self.assertIsNone(backward_asof([{"t":4}],refs,time="t",tolerance=2)[0][1])
