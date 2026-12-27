import unittest
from dynamic_programming import coin_change_combinations

class CoinCombinationTests(unittest.TestCase):
    def test_order_and_duplicates(self):
        self.assertEqual(coin_change_combinations(iter([1,2,2,5]), 5), 4)
        self.assertEqual(coin_change_combinations([4,6], 7), 0)
        self.assertEqual(coin_change_combinations([], 0), 1)
    def test_invalid(self):
        for coins, amount in (([0],1),([True],1),([1],-1)):
            with self.assertRaises(ValueError):
                coin_change_combinations(coins,amount)
