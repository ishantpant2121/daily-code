import unittest
from data_tools.transitions import *

class TransitionTests(unittest.TestCase):
    def test_counts_and_probs(self):
        seq=iter(["a","b","a","a","b"])
        self.assertEqual(transition_counts(seq),{"a":{"b":2,"a":1},"b":{"a":1}})
        self.assertEqual(transition_probabilities(["a","a","b"]),{"a":{"a":.5,"b":.5}})

    def test_missing_breaks(self):
        self.assertEqual(transition_counts(["a",None,"b"],break_on_none=True),{})
        self.assertEqual(transition_counts(["a",None,"b"]),{"a":{None:1},None:{"b":1}})
