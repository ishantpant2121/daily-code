import math
import unittest
from graphs import dag_shortest_paths, bellman_ford

class DAGShortestTests(unittest.TestCase):
    def test_negative_edges_and_unreachable(self):
        graph = {"s":[("a", 5),("b",2)], "a":[("t",-9)], "b":[("a",1)], "x":[("y",1)]}
        self.assertEqual(dag_shortest_paths(graph,"s"), {"s":0,"a":3,"b":2,"t":-6})
    def test_cycle_and_bad_weight(self):
        for graph in ({"x":[("x",0)]}, {"x":[("y",math.nan)]}):
            with self.assertRaises(ValueError):
                dag_shortest_paths(graph,"s")
