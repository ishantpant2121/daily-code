import unittest
from backend_utils.header_lookup import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(singleton_header([("X-A","1")],"x-a"),"1")
        with self.assertRaises(ValueError): singleton_header([("X-A","1"),("x-a","2")],"x-a")
