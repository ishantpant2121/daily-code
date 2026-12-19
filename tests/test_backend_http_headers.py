import unittest
from backend_utils.http_headers import normalize_headers
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(normalize_headers([("X-A"," a "),("x-a","b")]),{"x-a":["a","b"]})
        with self.assertRaises(ValueError): normalize_headers([("bad name","x")])
