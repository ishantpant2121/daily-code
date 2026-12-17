"""Exercise the actual installed backend JSON parser."""
import unittest

from backend_utils.json_body import parse_request


class RequestTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_request(b'{"x":1}'), {"x": 1})
        self.assertEqual(parse_request('{"name":"हिन्दी"}'.encode()), {"name": "हिन्दी"})

    def test_invalid(self):
        for raw in (b'[]', b'{"x":1,"x":2}', b'{"x":NaN}',
                    b'{"x":1e999}', b'{"nested":{"a":1,"a":2}}', b'\xff'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_request(raw)

    def test_limit(self):
        self.assertEqual(parse_request(b'{}', 2), {})
        for limit in (1, 0, True, -1):
            with self.assertRaises(ValueError):
                parse_request(b'{}', limit)
