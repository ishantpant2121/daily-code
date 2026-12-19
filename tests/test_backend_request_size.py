import unittest
from backend_utils.request_size import content_length
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(content_length(["12"],12),12)
        self.assertIsNone(content_length([],12))
        with self.assertRaises(ValueError): content_length(["13"],12)
        with self.assertRaises(ValueError): content_length(["1","1"],12)
