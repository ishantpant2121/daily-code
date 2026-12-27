import random
import unittest
from graphs import zero_one_bfs, dijkstra

class ZeroOneTests(unittest.TestCase):
    def test_random_graphs_match_dijkstra(self):
        rng = random.Random(9)
        for _ in range(25):
            graph = {i: [(j, rng.randrange(2)) for j in range(8) if rng.random() < .25]
                     for i in range(8)}
            self.assertEqual(zero_one_bfs(graph,0), dijkstra(graph,0))
    def test_invalid_weights_even_when_disconnected(self):
        for weight in (2, -.5, True):
            with self.assertRaises(ValueError):
                zero_one_bfs({"x":[("y",weight)]}, "s")
