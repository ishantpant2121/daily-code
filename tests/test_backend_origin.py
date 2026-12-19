import unittest
from backend_utils.origin import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(origin("https://EXAMPLE.com:443"),"https://example.com")
