import unittest
from algorithm_tools.trie import *

class TrieTests(unittest.TestCase):
    def test_prefixes(self):
        t=Trie()
        for word in ["apple","ape","app","bat","app",""]:t.insert(word)
        self.assertTrue(t.contains("app"))
        self.assertFalse(t.contains("ap"))
        self.assertEqual(t.complete("ap",limit=2),["ape","app"])
        self.assertEqual(t.complete("",limit=1),[""])
        self.assertEqual(t.complete("missing"),[])

    def test_deep_word(self):
        t=Trie()
        word="x"*1500
        t.insert(word)
        self.assertEqual(t.complete("x"),[word])
