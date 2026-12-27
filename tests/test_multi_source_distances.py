import unittest
from graphs import multi_source_distances

class MultiSourceTests(unittest.TestCase):
    def test_nearest_source_and_one_shot_edges(self):
        graph = {"a":iter(["b"]), "b":iter(["c"]), "d":iter(["c"]), "c":iter(["e"]), "z":[]}
        self.assertEqual(multi_source_distances(graph, iter(["a","d","a"])),
                         {"a":0,"d":0,"b":1,"c":1,"e":2})
    def test_empty_and_external_source(self):
        self.assertEqual(multi_source_distances({"a":["b"]}, []), {})
        self.assertEqual(multi_source_distances({}, ["a"]), {"a":0})
