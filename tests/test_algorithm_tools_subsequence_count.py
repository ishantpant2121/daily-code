import unittest
from algorithm_tools.subsequence_count import *

class SubsequenceTests(unittest.TestCase):
    def test_counts_and_empty(self):
        self.assertEqual(count_subsequence_occurrences("rabbbit","rabbit"),3)
        self.assertEqual(count_subsequence_occurrences("aaaa","aa"),6)
        self.assertEqual(count_subsequence_occurrences("abc",""),1)
        self.assertEqual(count_subsequence_occurrences("","a"),0)

    def test_iterables(self):
        self.assertEqual(count_subsequence_occurrences(iter([1,2,1,2]),iter([1,2])),3)
