import unittest
from data_tools.reshape import *

class ReshapeTests(unittest.TestCase):
    def test_order_and_missing_values(self):
        rows=[{"id":1,"a":2,"b":None},{"id":2,"a":3,"b":4}]
        result=list(melt_rows(rows,identifiers=["id"],measures=["b","a"]))
        self.assertEqual(result[0],{"id":1,"variable":"b","value":None})
        self.assertEqual(result[-1],{"id":2,"variable":"a","value":3})
        self.assertEqual(len(result),4)

    def test_collision(self):
        with self.assertRaises(ValueError):
            list(melt_rows([],identifiers=["value"],measures=["a"]))
        with self.assertRaises(KeyError):
            list(melt_rows([{}],identifiers=[],measures=["a"]))
