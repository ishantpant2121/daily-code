import random
import unittest
from range_queries.sliding_window import window_distinct_counts

class WindowDistinctTests(unittest.TestCase):
    def test_random_windows(self):
        rng = random.Random(1)
        for n in range(15):
            items = [rng.randrange(4) for _ in range(n)]
            for width in range(1,18):
                expected = [len(set(items[i:i+width])) for i in range(n-width+1)]
                self.assertEqual(window_distinct_counts(iter(items),width),expected)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            window_distinct_counts([],True)
