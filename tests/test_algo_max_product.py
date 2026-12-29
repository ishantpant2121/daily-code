import unittest
import dynamic_programming as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        from itertools import product
        from math import prod
        for n in range(1,5):
            for arr in product([-2,-1,0,1,2],repeat=n):
                self.assertEqual(f.maximum_subarray_product(iter(arr)),max(prod(arr[i:j]) for i in range(n) for j in range(i+1,n+1)))
        with self.assertRaises(ValueError): f.maximum_subarray_product([])
