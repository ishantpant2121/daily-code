import random
import unittest
from greedy import interval_intersections

class IntervalIntersectionTests(unittest.TestCase):
    def test_points_and_normalization(self):
        self.assertEqual(interval_intersections([(5,8),(1,4),(3,5)],[(0,1),(2,3),(8,10)]),
                         [(1,1),(2,3),(8,8)])
        self.assertEqual(interval_intersections([],[(0,3)]),[])
    def test_integer_point_reference(self):
        rng = random.Random(3)
        for _ in range(30):
            first = [tuple(sorted(rng.choices(range(10),k=2))) for _ in range(5)]
            second = [tuple(sorted(rng.choices(range(10),k=2))) for _ in range(5)]
            expand = lambda intervals: {i for a,b in intervals for i in range(a,b+1)}
            self.assertEqual(expand(interval_intersections(first,second)),expand(first)&expand(second))
