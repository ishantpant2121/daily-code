import unittest
from tabular_ops import grouped_rolling_mean

class GroupRollingTests(unittest.TestCase):
    def test_full_and_partial_windows(self):
        rows=[{"g":g,"x":x} for g,x in [("a",1),("b",5),("a",3),("a",5),("b",9)]]
        self.assertEqual(grouped_rolling_mean(rows,by="g",value="x",width=2),[None,None,2,4,7])
        self.assertEqual(grouped_rolling_mean(rows,by="g",value="x",width=2,min_periods=1),[1,5,2,4,7])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            grouped_rolling_mean([],by="g",value="x",width=2,min_periods=3)
