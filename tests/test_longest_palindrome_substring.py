import itertools
import unittest
from string_algorithms import longest_palindromic_substring

class LongestPalindromeTests(unittest.TestCase):
    def test_exhaustive_reference(self):
        for n in range(8):
            for chars in itertools.product("ab",repeat=n):
                text = "".join(chars)
                expected = max((text[i:j] for i in range(n+1) for j in range(i,n+1)
                                if text[i:j] == text[i:j][::-1]), key=len)
                self.assertEqual(longest_palindromic_substring(text),expected)
    def test_unicode_and_even(self):
        self.assertEqual(longest_palindromic_substring("x😀éé😀y"),"😀éé😀")
        self.assertEqual(longest_palindromic_substring("babad"),"bab")
