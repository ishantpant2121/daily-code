import unittest
from backend_utils.cors_policy import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(cors_headers("https://a.com",["https://b.com"]),{})
        self.assertEqual(cors_headers("https://a.com",["https://a.com"])["Vary"],"Origin")
