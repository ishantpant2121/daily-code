import unittest
from tabular_ops import deduplicate_rows

class DeduplicateTests(unittest.TestCase):
    def test_first_last_and_composite(self):
        records=[{"a":1,"b":1,"x":0},{"a":2,"b":1,"x":1},{"a":1,"b":1,"x":2}]
        self.assertEqual(deduplicate_rows(iter(records),by=["a","b"]),records[:2])
        self.assertEqual(deduplicate_rows(records,by=["a","b"],keep="last"),records[1:])
        self.assertEqual(deduplicate_rows([],by="a"),[])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            deduplicate_rows([{}],by="id")
        with self.assertRaises(ValueError):
            deduplicate_rows([],by=["a","a"])
