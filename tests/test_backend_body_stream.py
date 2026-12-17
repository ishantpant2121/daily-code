import unittest
from backend_utils.body_stream import collect_body, parse_stream
class BodyStreamTests(unittest.TestCase):
    def test_split_utf8(self):
        self.assertEqual(parse_stream([b'{"x":"\xc3', b'\xa9"}']), {"x":"é"})
    def test_stops_at_limit(self):
        def chunks():
            yield b'ab'
            yield b'cd'
            self.fail("consumed after overflow")
        with self.assertRaisesRegex(ValueError, "too large"): collect_body(chunks(),limit=3)
    def test_exact_and_bad_input(self):
        self.assertEqual(collect_body([b'', b'ab'],limit=2),b'ab')
        with self.assertRaises(TypeError): collect_body(["text"])
        with self.assertRaises(ValueError): parse_stream([b'[]'])
