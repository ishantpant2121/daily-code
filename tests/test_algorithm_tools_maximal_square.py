import unittest
from algorithm_tools.maximal_square import *

class MaximalSquareTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(largest_square_side([[1,1,1],[1,1,0],[1,1,1]]),2)
        self.assertEqual(largest_square_side([[1,1,1]]),1)
        self.assertEqual(largest_square_side([[0],[0]]),0)
        self.assertEqual(largest_square_side([]),0)

    def test_invalid(self):
        with self.assertRaises(ValueError): largest_square_side([[1],[1,0]])
        with self.assertRaises(ValueError): largest_square_side([[2]])
