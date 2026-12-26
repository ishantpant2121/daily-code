import unittest
from backend_utils.origin import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(origin("https://EXAMPLE.com:443"),"https://example.com")

    def test_ambiguous_authority_rejected(self):
        invalid = [" https://example.com", "https://example.com\n",
                   "https://good.example\\evil.example", "https://%65xample.com",
                   "https://example.com:", "https://example.com?",
                   "https://example.com#", "https://a..example", "https://[::1]junk"]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                origin(value)

    def test_ipv6_and_custom_port(self):
        self.assertEqual(origin("https://[0:0:0:0:0:0:0:1]:443"), "https://[::1]")
        self.assertEqual(origin("http://localhost:8080"), "http://localhost:8080")
