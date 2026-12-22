import unittest
from dynamic_programming import climbing_stairs


class StairDoublingTests(unittest.TestCase):
    def test_against_linear_reference(self):
        a, b = 1, 1
        for n in range(1001):
            self.assertEqual(climbing_stairs(n), a)
            a, b = b, a + b

    def test_large_recurrence(self):
        self.assertEqual(climbing_stairs(100000),
                         climbing_stairs(99999) + climbing_stairs(99998))

    def test_invalid(self):
        for n in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                climbing_stairs(n)
