import unittest
from backend_utils.range_response import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(range_response("bytes=1-3",10)[2]["Content-Range"],"bytes 1-3/10")
