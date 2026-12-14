import random
import unittest
from range_queries.prefix_grid import PrefixGrid

class GridTests(unittest.TestCase):
    def test_all_rectangles(self):
        rng = random.Random(19)
        rows = [[rng.randrange(-9,10) for _ in range(7)] for _ in range(5)]
        grid = PrefixGrid(rows)
        for top in range(6):
            for bottom in range(top,6):
                for left in range(8):
                    for right in range(left,8):
                        expected = sum(sum(row[left:right]) for row in rows[top:bottom])
                        self.assertEqual(grid.query(top,left,bottom,right),expected)

    def test_ragged(self):
        with self.assertRaises(ValueError):
            PrefixGrid([[1],[2,3]])
