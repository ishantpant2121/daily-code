import unittest
from algorithm_tools.tree_centroids import *

class CentroidTests(unittest.TestCase):
    def test_star_and_even_path(self):
        self.assertEqual(tree_centroids(range(5),[(0,i) for i in range(1,5)]),[0])
        self.assertEqual(tree_centroids(range(4),[(0,1),(1,2),(2,3)]),[1,2])
        self.assertEqual(tree_centroids([None],[]),[None])

    def test_invalid(self):
        with self.assertRaises(ValueError): tree_centroids(range(4),[(0,1),(0,1),(2,3)])
