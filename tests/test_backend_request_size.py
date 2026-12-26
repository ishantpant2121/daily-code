import unittest
from backend_utils.request_size import content_length
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(content_length(["12"],12),12)
        self.assertIsNone(content_length([],12))
        with self.assertRaises(ValueError): content_length(["13"],12)
        with self.assertRaises(ValueError): content_length(["1","1"],12)

    def test_invalid_limits_and_value_types(self):
        for limit in (True, 1.5, float("nan"), float("inf"), -1, "5"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                content_length(["999"], limit)
        self.assertEqual(content_length(["0"], 0), 0)
        with self.assertRaises(ValueError):
            content_length([b"10"], 20)
