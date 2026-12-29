import unittest
import range_queries.sliding_window as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        from itertools import product
        for n in range(5):
            for arr in product("abc",repeat=n):
                for limit in range(4):
                    expected = sum(len(set(arr[i:j]))<=limit for i in range(n) for j in range(i+1,n+1))
                    self.assertEqual(f.count_subarrays_at_most_distinct(iter(arr),limit),expected)
        with self.assertRaises(ValueError): f.count_subarrays_at_most_distinct([], -1)
