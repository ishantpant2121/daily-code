import unittest
from dynamic_programming import knapsack_01


class KnapsackCapacityTests(unittest.TestCase):
    def test_large_capacity(self):
        self.assertEqual(knapsack_01([4, 7, 2], [2, 3, 0], 10**9), 13)

    def test_ineligible_and_zero_weight(self):
        self.assertEqual(knapsack_01([100, 5, -3], [10, 0, 0], 2), 5)
