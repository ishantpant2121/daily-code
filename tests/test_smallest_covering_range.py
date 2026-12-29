import unittest
from heaps import smallest_covering_range

class CoveringRangeTests(unittest.TestCase):
    def test_known_case_and_tie(self):
        streams=[[4,10,15,24,26],[0,9,12,20],[5,18,22,30]]
        self.assertEqual(smallest_covering_range(map(iter,streams)),(20,24))
        self.assertEqual(smallest_covering_range([[1,4],[2,5]]),(1,2))
        self.assertIsNone(smallest_covering_range([[],[1]]))
    def test_invalid_consumed_order(self):
        with self.assertRaises(ValueError):
            smallest_covering_range([[3,1],[4]])
