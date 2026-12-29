import unittest
import string_algorithms as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        from itertools import product
        from collections import Counter
        for n in range(6):
            for chars in product("abc",repeat=n):
                text = "".join(chars)
                for required in ("","a","aa","abc"):
                    need = Counter(required)
                    valid = [text[i:j] for i in range(n+1) for j in range(i,n+1) if not (need-Counter(text[i:j]))]
                    expected = min(valid,key=len,default="")
                    self.assertEqual(f.minimum_covering_substring(text,required),expected)
        self.assertEqual(f.minimum_covering_substring("ADOBECODEBANC","ABC"),"BANC")
