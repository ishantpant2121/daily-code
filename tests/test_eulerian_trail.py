import unittest
from collections import Counter
from graphs import eulerian_trail

class EulerianTests(unittest.TestCase):
    def test_multigraph_edge_inventory(self):
        edges=[("a","b"),("a","b"),("a","a"),("b","c")]
        path=eulerian_trail(iter(edges))
        self.assertEqual(Counter(frozenset(e) for e in zip(path,path[1:])),
                         Counter(frozenset(e) for e in edges))
        self.assertEqual({path[0],path[-1]},{"b","c"})
    def test_impossible_and_empty(self):
        self.assertIsNone(eulerian_trail([(1,2),(1,3),(1,4)]))
        self.assertIsNone(eulerian_trail([(1,1),(2,2)]))
        self.assertEqual(eulerian_trail([]),[])
