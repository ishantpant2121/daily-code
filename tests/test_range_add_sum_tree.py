import random
import unittest
from range_queries.segment_tree import RangeAddSumTree

class LazyRangeTests(unittest.TestCase):
    def test_random_updates_against_list(self):
        rng = random.Random(7)
        for n in (1,5,16,31):
            values = [rng.randrange(-10,11) for _ in range(n)]
            tree = RangeAddSumTree(values)
            for _ in range(150):
                a,b = sorted(rng.choices(range(n+1),k=2))
                if rng.random() < .6:
                    delta = rng.randrange(-5,6)
                    tree.add(a,b,delta)
                    for i in range(a,b):
                        values[i] += delta
                else:
                    self.assertEqual(tree.query(a,b),sum(values[a:b]))
            self.assertEqual(tree.query(0,n),sum(values))
    def test_empty_and_bounds(self):
        tree = RangeAddSumTree([])
        tree.add(0,0,10)
        self.assertEqual(tree.query(0,0),0)
        with self.assertRaises(IndexError):
            tree.query(0,1)
