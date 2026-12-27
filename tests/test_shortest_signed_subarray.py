import itertools
import unittest
from range_queries.sliding_window import shortest_subarray_at_least

class ShortestSignedTests(unittest.TestCase):
    def test_exhaustive_signed_sequences(self):
        for values in itertools.product(range(-2,3),repeat=4):
            for target in range(-2,6):
                expected = min((j-i for i in range(len(values)) for j in range(i+1,len(values)+1)
                                if sum(values[i:j]) >= target),default=None)
                self.assertEqual(shortest_subarray_at_least(iter(values),target),expected)
    def test_no_empty_subarray(self):
        self.assertIsNone(shortest_subarray_at_least([],0))
        self.assertIsNone(shortest_subarray_at_least([-2],0))
