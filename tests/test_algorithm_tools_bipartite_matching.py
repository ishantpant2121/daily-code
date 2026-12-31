import unittest
from algorithm_tools.bipartite_matching import *

class MatchingTests(unittest.TestCase):
    def test_augmenting_path(self):
        graph={"a":[1,2],"b":[1],"c":[2,3]}
        matching=maximum_matching(graph)
        self.assertEqual(len(matching),3)
        self.assertEqual(len(set(matching.values())),3)
        self.assertTrue(all(v in graph[u] for u,v in matching.items()))

    def test_none_and_impossible(self):
        self.assertEqual(maximum_matching({1:[None],2:[None],3:[]}),{1:None})
        self.assertEqual(maximum_matching({}),{})
