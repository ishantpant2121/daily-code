import random
import unittest
from range_queries.segment_tree import RangeSumTree

class SegmentTests(unittest.TestCase):
    def test_updates_and_ranges(self):
        rng = random.Random(12)
        for n in (1,3,8,17):
            values = [rng.randrange(-9,10) for _ in range(n)]
            tree = RangeSumTree(values)
            for _ in range(20):
                i = rng.randrange(n)
                values[i] = rng.randrange(-9,10)
                tree.set(i,values[i])
                for left in range(n+1):
                    for right in range(left,n+1):
                        self.assertEqual(tree.query(left,right),sum(values[left:right]))

    def test_empty(self):
        self.assertEqual(RangeSumTree([]).query(0,0),0)
