import random
import unittest
from range_queries.fenwick import FenwickTree

class FenwickBuildTests(unittest.TestCase):
    def test_all_ranges_and_update(self):
        rng = random.Random(52)
        values = [rng.randrange(-20,21) for _ in range(31)]
        tree = FenwickTree.from_values(iter(values))
        tree.add(17,10)
        values[17] += 10
        for left in range(len(values)+1):
            for right in range(left,len(values)+1):
                self.assertEqual(tree.range_sum(left,right),sum(values[left:right]))
    def test_empty_and_validation(self):
        self.assertEqual(FenwickTree.from_values([]).range_sum(0,0),0)
        with self.assertRaises(ValueError):
            FenwickTree.from_values([1,True])
        with self.assertRaises(IndexError):
            FenwickTree.from_values([1]).range_sum(1,0)
