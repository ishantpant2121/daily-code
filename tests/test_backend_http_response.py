import unittest
from backend_utils.http_response import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(prepare_response("HEAD",200,b"abc"),(b"",{"Content-Length":"3"}))
        self.assertEqual(prepare_response("GET",204,b"abc"),(b"",{}))
