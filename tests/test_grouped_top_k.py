import unittest
from tabular_ops import grouped_top_k

class GroupTopTests(unittest.TestCase):
    def test_ties_and_groups(self):
        rows=[{"g":"a","s":s,"i":i} for i,s in enumerate([3,9,9,9,0])]
        rows.append({"g":"b","s":1})
        result=grouped_top_k(iter(rows),by="g",score="s",k=2)
        self.assertEqual(result[("a",)],rows[1:3])
        self.assertEqual(result[("b",)],[rows[-1]])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            grouped_top_k([],by="g",score="s",k=0)
