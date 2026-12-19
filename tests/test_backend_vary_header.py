import unittest
from backend_utils.vary_header import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(merge_vary("Accept","accept, Origin"),"Accept, Origin")
