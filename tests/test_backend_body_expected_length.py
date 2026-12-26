import unittest
from backend_utils.body_stream import collect_body, parse_stream

class ExactBodyTests(unittest.TestCase):
    def test_exact_and_zero_length(self):
        self.assertEqual(collect_body([], expected_length=0), b"")
        self.assertEqual(parse_stream([b'{"a"', b':1}'], expected_length=7), {"a": 1})

    def test_mismatch_short_and_oversized(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            collect_body([b"x"], expected_length=2)
        def stream():
            yield b"abc"
            self.fail("read past declared body size")
        with self.assertRaises(ValueError):
            collect_body(stream(), expected_length=2)

    def test_limits_validated_before_consumption(self):
        for expected in (True, -1, 3):
            with self.assertRaises(ValueError):
                collect_body([], limit=2, expected_length=expected)
