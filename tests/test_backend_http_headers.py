import unittest
from backend_utils.http_headers import normalize_headers
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(normalize_headers([("X-A"," a "),("x-a","b")]),{"x-a":["a","b"]})
        with self.assertRaises(ValueError): normalize_headers([("bad name","x")])

    def test_rejects_non_octets_and_control_values(self):
        for value in ("a\r\nb", "\0", "\x7f", "\u0100", "\ud800", b"bytes"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_headers([("X-Test", value)])
        self.assertEqual(normalize_headers([("X-Test", " \tcafé\t ")]),
                         {"x-test": ["café"]})
        with self.assertRaises(ValueError):
            normalize_headers([(b"X-Test", "value")])
