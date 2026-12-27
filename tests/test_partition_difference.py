import itertools
import unittest
from dynamic_programming import minimum_partition_difference

class PartitionDifferenceTests(unittest.TestCase):
    def test_exhaustive_reference(self):
        for items in itertools.product(range(4), repeat=4):
            total = sum(items)
            expected = min(abs(total-2*sum(v for i,v in enumerate(items) if mask>>i&1))
                           for mask in range(1<<len(items)))
            self.assertEqual(minimum_partition_difference(iter(items)), expected)
    def test_edge_cases(self):
        self.assertEqual(minimum_partition_difference([]), 0)
        self.assertEqual(minimum_partition_difference([0,9]), 9)
        with self.assertRaises(ValueError):
            minimum_partition_difference([1,-1])
