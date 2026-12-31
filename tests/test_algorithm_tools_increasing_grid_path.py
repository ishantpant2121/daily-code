import unittest
from algorithm_tools.increasing_grid_path import *

class IncreasingGridTests(unittest.TestCase):
    def test_snake_and_plateau(self):
        self.assertEqual(longest_increasing_grid_path([[1,2,3],[6,5,4]]),6)
        self.assertEqual(longest_increasing_grid_path([[1,1],[1,1]]),1)
        self.assertEqual(longest_increasing_grid_path([[]]),0)

    def test_ragged(self):
        with self.assertRaises(ValueError): longest_increasing_grid_path([[1],[1,2]])
