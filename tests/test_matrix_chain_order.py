import unittest
from dynamic_programming import matrix_chain_order

class MatrixChainTests(unittest.TestCase):
    def test_known_optimal_cost(self):
        self.assertEqual(matrix_chain_order([10,30,5,60]), (4500, "((A1 × A2) × A3)"))
        self.assertEqual(matrix_chain_order([30,35,15,5,10,20,25])[0],15125)
        self.assertEqual(matrix_chain_order([3,4]), (0,"A1"))
    def test_invalid(self):
        for dims in ([],[2],[2,0],[2,False]):
            with self.assertRaises(ValueError):
                matrix_chain_order(dims)
