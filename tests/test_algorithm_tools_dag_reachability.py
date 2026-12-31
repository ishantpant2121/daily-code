import unittest
from algorithm_tools.dag_reachability import *

class ReachabilityTests(unittest.TestCase):
    def test_diamond_and_implicit_sink(self):
        self.assertEqual(dag_reachability({"a":["b","c"],"b":["d"],"c":["d","d"]}),
                         {"a":{"b","c","d"},"b":{"d"},"c":{"d"},"d":set()})

    def test_cycles(self):
        with self.assertRaises(ValueError): dag_reachability({1:[2],2:[1]})
        self.assertEqual(dag_reachability({}),{})
