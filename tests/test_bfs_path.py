import unittest
from graphs import bfs_shortest_path

class BFSPathTests(unittest.TestCase):
    def test_shortest_and_sink(self):
        graph = {"a": iter(["b","c"]), "b": ["d"], "c": ["e"], "d": ["e"]}
        self.assertEqual(bfs_shortest_path(graph, "a", "e"), (2, ["a","c","e"]))
    def test_unreachable_and_same_node(self):
        self.assertEqual(bfs_shortest_path({"a":["b"],"b":["a"]}, "a","c"), (None, []))
        self.assertEqual(bfs_shortest_path({}, None, None), (0, [None]))
