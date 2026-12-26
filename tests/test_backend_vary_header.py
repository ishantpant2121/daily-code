import unittest
from backend_utils.vary_header import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(merge_vary("Accept","accept, Origin"),"Accept, Origin")

    def test_validates_even_after_wildcard(self):
        self.assertEqual(merge_vary("Accept, *", "Origin"), "*")
        self.assertEqual(merge_vary("", ",Accept,,"), "Accept")
        for value in ("X Bad", "Origin\r\nX-Injected", "Accept:"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                merge_vary("*", value)
