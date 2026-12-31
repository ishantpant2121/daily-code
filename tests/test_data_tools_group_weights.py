import unittest
from data_tools.group_weights import *

class GroupWeightTests(unittest.TestCase):
    def test_weights_and_zero(self):
        rows=[{"g":"a","v":2,"w":1},{"g":"a","v":8,"w":3},{"g":"b","v":4,"w":0}]
        self.assertEqual(grouped_weighted_mean(rows,group="g",value="v",weight="w"),{"a":6.5,"b":None})

    def test_negative(self):
        with self.assertRaises(ValueError):
            grouped_weighted_mean([{"g":1,"v":1,"w":-1}],group="g",value="v",weight="w")
