import unittest

from greedy import fractional_knapsack


class FractionalKnapsackPrecisionTests(unittest.TestCase):
    def test_full_item_intermediate_overflow(self):
        self.assertEqual(fractional_knapsack([(1e308, 10)], 10), 1e308)

    def test_partial_item_intermediate_overflow(self):
        self.assertEqual(fractional_knapsack([(1e308, 10)], 5), 5e307)

    def test_overflowing_density_order(self):
        self.assertEqual(
            fractional_knapsack([(1e308, 0.25), (1e308, 0.125)], 0.125),
            1e308,
        )

    def test_underflowing_fraction(self):
        self.assertEqual(fractional_knapsack([(1e308, 1e308)], 1e-308), 1e-308)

    def test_normal_generator(self):
        self.assertEqual(fractional_knapsack(iter([(60, 10), (100, 20), (120, 30)]), 50), 240.0)
