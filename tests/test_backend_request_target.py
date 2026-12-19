import unittest
from backend_utils.request_target import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(split_target("/items?q=1"),("/items","q=1"))
        with self.assertRaises(ValueError): split_target("//host")
