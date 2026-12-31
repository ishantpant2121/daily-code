import unittest
from data_tools.online_moments import *

class OnlineMomentsTests(unittest.TestCase):
    def test_partition_merge(self):
        a, b = OnlineMoments(), OnlineMoments()
        for x in (1, 2): a.update(x)
        for x in (3, 4): b.update(x)
        a.merge(b)
        self.assertEqual(a.count, 4)
        self.assertAlmostEqual(a.mean, 2.5)
        self.assertAlmostEqual(a.variance(), 1.25)
        self.assertAlmostEqual(a.variance(sample=True), 5/3)

    def test_empty_and_failed_update(self):
        a = OnlineMoments()
        with self.assertRaises(ValueError): a.variance()
        with self.assertRaises(ValueError): a.update(float("nan"))
        self.assertEqual(a.count, 0)
        a.merge(OnlineMoments().update(9))
        self.assertEqual(a.mean, 9)
