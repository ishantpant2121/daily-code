import unittest
from tabular_ops import join_rows

class JoinTests(unittest.TestCase):
    def test_duplicate_matches_and_outer_rows(self):
        left=[{"id":1,"x":"a"},{"id":2,"x":"b"}]
        right=[{"id":1,"y":3},{"id":1,"y":4},{"id":3,"y":5}]
        self.assertEqual(list(join_rows(iter(left),iter(right),on="id",how="full")),
                         [(left[0],right[0]),(left[0],right[1]),(left[1],None),(None,right[2])])
        self.assertEqual(len(list(join_rows(left,right,on="id"))),2)
    def test_composite_and_invalid(self):
        self.assertEqual(list(join_rows([{"a":1,"b":2}],[{"a":1,"b":3}],on=["a","b"])),[])
        with self.assertRaises(ValueError):
            list(join_rows([{}],[],on="id"))
