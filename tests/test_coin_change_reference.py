"""Coin change checks against a breadth-first reference."""
import unittest
from collections import deque
from itertools import combinations
from dynamic_programming import coin_change


class CoinChangeReferenceTests(unittest.TestCase):
    def test_small_denominations(self):
        for size in range(5):
            for coins in combinations(range(1, 6), size):
                for amount in range(16):
                    queue = deque([(0, 0)])
                    seen = {0}
                    expected = -1
                    while queue:
                        total, depth = queue.popleft()
                        if total == amount:
                            expected = depth
                            break
                        for coin in coins:
                            nxt = total + coin
                            if nxt <= amount and nxt not in seen:
                                seen.add(nxt)
                                queue.append((nxt, depth + 1))
                    self.assertEqual(coin_change(iter(coins), amount), expected)
