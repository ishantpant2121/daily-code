import unittest
from dynamic_programming import coin_change


class CoinChangeScalingTests(unittest.TestCase):
    def test_large_common_divisor(self):
        self.assertEqual(coin_change([200000000, 300000000], 700000000), 3)

    def test_impossible_large_amount(self):
        self.assertEqual(coin_change([6, 10], 1000000001), -1)

    def test_no_usable_coins(self):
        self.assertEqual(coin_change([100], 9), -1)
        self.assertEqual(coin_change([], 0), 0)

    def test_filter_before_scaling(self):
        self.assertEqual(coin_change(iter([4, 6, 101]), 10), 2)
