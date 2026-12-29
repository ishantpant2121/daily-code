import itertools
import unittest
from string_algorithms import longest_common_substring

class CommonSubstringTests(unittest.TestCase):
    def test_reference(self):
        for a in map("".join,itertools.product("ab",repeat=4)):
            for b in map("".join,itertools.product("ab",repeat=4)):
                expected=max((a[i:j] for i in range(len(a)+1) for j in range(i,len(a)+1)
                              if a[i:j] in b),key=len)
                self.assertEqual(longest_common_substring(a,b),expected)
    def test_unicode_and_empty(self):
        self.assertEqual(longest_common_substring("x😀éy","z😀éq"),"😀é")
        self.assertEqual(longest_common_substring("abc",""),"")
