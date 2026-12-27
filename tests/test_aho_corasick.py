import random
import unittest
from string_algorithms import AhoCorasick, kmp_search

class MultiPatternTests(unittest.TestCase):
    def test_suffixes_and_overlaps(self):
        matcher = AhoCorasick(["he","she","hers","his","he"])
        self.assertEqual(matcher.search("ushers"), {"he":[2],"she":[1],"hers":[2],"his":[]})
        self.assertEqual(AhoCorasick(["a","aa"]).search("aaa"), {"a":[0,1,2],"aa":[0,1]})
    def test_random_reference(self):
        rng = random.Random(5)
        for _ in range(30):
            patterns = ["".join(rng.choices("ab",k=rng.randrange(1,5))) for _ in range(8)]
            text = "".join(rng.choices("ab",k=60))
            self.assertEqual(AhoCorasick(patterns).search(text),
                             {p:kmp_search(text,p) for p in patterns})
        with self.assertRaises(ValueError):
            AhoCorasick([""])
