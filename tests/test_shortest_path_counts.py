import unittest
from graphs import shortest_path_counts

class ShortestCountsTests(unittest.TestCase):
    def test_diamond_duplicate_and_cycle(self):
        graph = {"s":["a","a","b"], "a":["t","s"], "b":["t"], "t":["s"]}
        self.assertEqual(shortest_path_counts(graph,"s"), {"s":(0,1),"a":(1,1),"b":(1,1),"t":(2,2)})
    def test_layered_counts(self):
        graph = {0:[1,2],1:[3,4],2:[3,4],3:[5],4:[5]}
        self.assertEqual(shortest_path_counts(graph,0)[5], (3,4))
