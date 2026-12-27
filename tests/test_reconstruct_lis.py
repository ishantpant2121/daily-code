import itertools
import unittest
from dynamic_programming import reconstruct_lis, longest_increasing_subsequence

class ReconstructLISTests(unittest.TestCase):
    def test_exhaustive_short_sequences(self):
        for values in itertools.product(range(3), repeat=5):
            result = reconstruct_lis(iter(values))
            self.assertEqual(len(result), longest_increasing_subsequence(values))
            self.assertTrue(all(a < b for a,b in zip(result,result[1:])))
            remaining = iter(values)
            self.assertTrue(all(any(value == x for x in remaining) for value in result))
    def test_empty_and_duplicates(self):
        self.assertEqual(reconstruct_lis([]), [])
        self.assertEqual(reconstruct_lis([1,1,1]), [1])
