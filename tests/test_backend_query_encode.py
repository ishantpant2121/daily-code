import unittest
from backend_utils.query_encode import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(encode_query({"q":["a b","c"]}),"q=a+b&q=c")
