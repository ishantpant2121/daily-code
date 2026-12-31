import unittest
from algorithm_tools.functional_cycles import *

class FunctionalCycleTests(unittest.TestCase):
    def test_tail_cycle_and_terminal(self):
        self.assertEqual(successor_cycles({"x":"a","a":"b","b":"a","c":"c","d":None}),
                         [["a","b"],["c"]])

    def test_unknown_and_long_chain(self):
        with self.assertRaises(ValueError): successor_cycles({1:2})
        self.assertEqual(successor_cycles({i:i+1 if i<3000 else None for i in range(3001)}),[])
