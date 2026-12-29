import unittest
from tabular_ops import group_numeric_summary

class GroupSummaryTests(unittest.TestCase):
    def test_composite_keys_and_cancellation(self):
        rows=[{"team":"a","day":1,"x":1e308},{"team":"a","day":1,"x":-1e308},
              {"team":"a","day":2,"x":3}]
        result=group_numeric_summary(iter(rows),by=["team","day"],value="x")
        self.assertEqual(result[("a",1)],{"count":2,"sum":0,"mean":0,"min":-1e308,"max":1e308})
        self.assertEqual(result[("a",2)]["mean"],3)
    def test_invalid_numeric_and_keys(self):
        for rows in ([{"x":1}],[{"k":[],"x":1}],[{"k":1,"x":True}]):
            with self.assertRaises(ValueError):
                group_numeric_summary(rows,by="k",value="x")
