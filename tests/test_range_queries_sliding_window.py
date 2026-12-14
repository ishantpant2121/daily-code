import random
import unittest
from range_queries.sliding_window import window_maximum

class WindowTests(unittest.TestCase):
    def test_against_naive(self):
        rng = random.Random(7)
        for n in range(30):
            values = [rng.randrange(-5,6) for _ in range(n)]
            for width in range(1,n+3):
                expected = [max(values[i:i+width]) for i in range(n-width+1)]
                self.assertEqual(window_maximum(iter(values),width),expected)

    def test_invalid_width(self):
        for width in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                window_maximum([],width)
