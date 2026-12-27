import unittest
from graphs import bipartite_coloring

class BipartiteTests(unittest.TestCase):
    def test_disconnected_and_neighbor_only(self):
        graph = {"a": iter(["b","d"]), "b":["c"], "c":["d"], "e":[]}
        colors = bipartite_coloring(graph)
        self.assertEqual(set(colors), set("abcde"))
        for a,b in [("a","b"),("a","d"),("b","c"),("c","d")]:
            self.assertNotEqual(colors[a], colors[b])
    def test_odd_cycle_and_self_loop(self):
        self.assertIsNone(bipartite_coloring({0:[1],1:[2],2:[0]}))
        self.assertIsNone(bipartite_coloring({0:[0]}))
        self.assertEqual(bipartite_coloring({}), {})
