import random
import unittest
from range_queries.fenwick import FrequencyFenwick

class FrequencyTests(unittest.TestCase):
    def test_random_updates_and_all_ranks(self):
        rng=random.Random(7)
        counts=[0]*17
        tree=FrequencyFenwick(counts)
        for _ in range(100):
            i=rng.randrange(len(counts))
            delta=rng.randrange(-counts[i],4)
            counts[i]+=delta
            tree.add(i,delta)
            expected=[i for i,n in enumerate(counts) for _ in range(n)]
            self.assertEqual([tree.select(rank) for rank in range(len(expected))],expected)
    def test_invalid(self):
        tree=FrequencyFenwick([0,2])
        with self.assertRaises(ValueError):
            tree.add(0,-1)
        with self.assertRaises(IndexError):
            tree.select(2)
