import unittest
from algorithm_tools.vertex_cover import *

class CoverTests(unittest.TestCase):
    def test_all_small_bipartite_graphs(self):
        from algorithm_tools.bipartite_matching import maximum_matching
        for mask in range(512):
            graph={u:[v for v in range(3) if mask & (1 << (u*3+v))] for u in range(3)}
            left,right=minimum_vertex_cover(graph)
            self.assertEqual(len(left)+len(right),len(maximum_matching(graph)))
            self.assertTrue(all(u in left or v in right for u,vs in graph.items() for v in vs))

    def test_isolated(self):
        self.assertEqual(minimum_vertex_cover({"a":[]}), (set(),set()))
