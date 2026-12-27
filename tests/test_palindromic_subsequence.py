import itertools
import unittest
from dynamic_programming import longest_palindromic_subsequence_length

class PalindromicSubsequenceTests(unittest.TestCase):
    def test_exhaustive_binary_strings(self):
        for letters in itertools.product("ab", repeat=6):
            expected = 0
            for mask in range(64):
                candidate = [v for i,v in enumerate(letters) if mask>>i&1]
                if candidate == candidate[::-1]:
                    expected = max(expected,len(candidate))
            self.assertEqual(longest_palindromic_subsequence_length(letters), expected)
    def test_examples(self):
        self.assertEqual(longest_palindromic_subsequence_length("bbbab"),4)
        self.assertEqual(longest_palindromic_subsequence_length(""),0)
