import unittest
from graphs import undirected_cuts

class UndirectedCutTests(unittest.TestCase):
    def test_parallel_cycle_and_disconnected(self):
        edges=[(0,1),(1,2),(2,0),(2,3),(3,4),(3,4),(4,4),(7,8)]
        self.assertEqual(undirected_cuts(range(9),edges), ([(2,3),(7,8)],[2,3]))
    def test_deep_chain(self):
        edges=[(i,i+1) for i in range(2000)]
        self.assertEqual(undirected_cuts([],edges),(edges,list(range(1,2000))))
