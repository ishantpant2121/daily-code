import unittest
from tabular_ops import grouped_lag

class GroupLagTests(unittest.TestCase):
    def test_interleaved_groups(self):
        rows=[{"g":g,"x":x} for g,x in [("a",1),("b",5),("a",2),("a",3),("b",6)]]
        self.assertEqual(grouped_lag(iter(rows),by="g",value="x"),[None,None,1,2,5])
        self.assertEqual(grouped_lag(rows,by="g",value="x",lag=2,default=0),[0,0,0,1,0])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            grouped_lag([{"g":1}],by="g",value="x")
