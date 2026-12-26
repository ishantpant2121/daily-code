import unittest
from backend_utils.byte_ranges import byte_range
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(byte_range("bytes=-3",10),(7,9))
        self.assertEqual(byte_range("bytes=2-99",10),(2,9))
        with self.assertRaises(ValueError): byte_range("bytes=10-",10)

    def test_oversized_numbers_are_bounded(self):
        huge = "9" * 5000
        self.assertEqual(byte_range("bytes=-" + huge, 20), (0, 19))
        self.assertEqual(byte_range("bytes=2-" + huge, 20), (2, 19))
        with self.assertRaises(ValueError):
            byte_range("bytes=" + huge + "-", 20)
        with self.assertRaises(ValueError):
            byte_range("bytes=-" + "1" * 9000, 20)
        for size in (True, 3.5, -1):
            with self.assertRaises(ValueError):
                byte_range("bytes=0-", size)
