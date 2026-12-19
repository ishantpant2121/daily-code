import unittest
from backend_utils.byte_ranges import byte_range
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(byte_range("bytes=-3",10),(7,9))
        self.assertEqual(byte_range("bytes=2-99",10),(2,9))
        with self.assertRaises(ValueError): byte_range("bytes=10-",10)
