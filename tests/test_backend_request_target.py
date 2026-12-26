import unittest
from backend_utils.request_target import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(split_target("/items?q=1"),("/items","q=1"))
        with self.assertRaises(ValueError): split_target("//host")

    def test_refuses_silent_repairs(self):
        for target in ("/foo%xy", "/foo%", "/foo\\bar", "/x\t/y", "/foo#bar"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                split_target(target)
        self.assertEqual(split_target("/a%2Fb?x=%26"), ("/a%2Fb", "x=%26"))
