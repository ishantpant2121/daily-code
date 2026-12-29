import unittest
from tabular_ops import contingency_counts

class ContingencyTests(unittest.TestCase):
    def test_sparse_pairs_and_order(self):
        records=[{"r":"b","c":2},{"r":"a","c":1},{"r":"b","c":2},{"r":"a","c":2}]
        self.assertEqual(contingency_counts(iter(records),row_field="r",column_field="c"),
                         ([("b",),("a",)],[(2,),(1,)],[[2,0],[1,1]]))
    def test_empty_and_missing(self):
        self.assertEqual(contingency_counts([],row_field="r",column_field="c"),([],[],[]))
        with self.assertRaises(ValueError):
            contingency_counts([{"r":1}],row_field="r",column_field="c")
