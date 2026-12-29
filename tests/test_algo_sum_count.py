import unittest
import range_queries.sliding_window as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        from itertools import product
        for n in range(5):
            for arr in product([-1,0,1],repeat=n):
                for target in (-2,0,2):
                    expected = sum(sum(arr[i:j])==target for i in range(n) for j in range(i+1,n+1))
                    self.assertEqual(f.count_subarrays_with_sum(iter(arr),target),expected)
        with self.assertRaises(ValueError): f.count_subarrays_with_sum([True],1)
