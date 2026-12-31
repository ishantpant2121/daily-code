import unittest
from data_tools.coalesce import *

class CoalesceTests(unittest.TestCase):
    def test_falsey_values_and_no_mutation(self):
        rows=[{"a":None,"b":0},{"a":"","b":"fallback"},{}]
        result=list(coalesce_rows(rows,sources=["a","b"],target="out",default=-1))
        self.assertEqual([row["out"] for row in result],[0,"",-1])
        self.assertNotIn("out",rows[0])

    def test_empty_sources(self):
        with self.assertRaises(ValueError):
            list(coalesce_rows([],sources=[],target="out"))
