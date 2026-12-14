import random
import unittest
from range_queries.fenwick import FenwickTree

class FenwickTests(unittest.TestCase):
    def test_random_updates(self):
        rng = random.Random(42)
        values = [0]*31
        tree = FenwickTree(len(values))
        for _ in range(200):
            i = rng.randrange(len(values))
            delta = rng.randrange(-20,21)
            values[i] += delta
            tree.add(i,delta)
            for end in range(len(values)+1):
                self.assertEqual(tree.prefix(end),sum(values[:end]))

    def test_empty(self):
        tree = FenwickTree(0)
        self.assertEqual(tree.prefix(0),0)
        with self.assertRaises(IndexError):
            tree.add(0,1)
