import random
import unittest
from range_queries.sparse_table import RangeMinimum

class SparseTests(unittest.TestCase):
    def test_all_intervals(self):
        rng = random.Random(31)
        for n in range(1,40):
            values = [rng.randrange(-10,11) for _ in range(n)]
            table = RangeMinimum(iter(values))
            for left in range(n):
                for right in range(left+1,n+1):
                    self.assertEqual(table.query(left,right),min(values[left:right]))

    def test_invalid(self):
        with self.assertRaises(IndexError):
            RangeMinimum([]).query(0,1)
