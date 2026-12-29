import unittest
import matrix_algorithms as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        from itertools import product
        for bits in product([False,True],repeat=9):
            grid = [bits[i:i+3] for i in range(0,9,3)]
            expected = max([0]+[(b-a)*(d-c) for a in range(3) for b in range(a+1,4) for c in range(3) for d in range(c+1,4) if all(grid[r][k] for r in range(a,b) for k in range(c,d))])
            self.assertEqual(f.largest_true_rectangle(grid),expected)
        with self.assertRaises(ValueError): f.largest_true_rectangle([[True],[]])
