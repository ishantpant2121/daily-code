import unittest
from greedy import activity_selection, merge_intervals, minimum_interval_removals

class UnorderedIntervalTests(unittest.TestCase):
    def test_nan_endpoints(self):
        for function in (activity_selection, merge_intervals, minimum_interval_removals):
            for interval in ((float("nan"), 2), (1, float("nan"))):
                with self.subTest(function=function.__name__, interval=interval):
                    with self.assertRaises(ValueError):
                        function([interval])

    def test_valid_intervals(self):
        self.assertEqual(activity_selection([(0, 1), (1, 2)]), [(0, 1), (1, 2)])
        self.assertEqual(merge_intervals([(1, 1), (1, 2)]), [(1, 2)])
