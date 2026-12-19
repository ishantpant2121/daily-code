import unittest
from backend_utils.json_response import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        body,headers=json_response({"x":"é"})
        self.assertEqual(int(headers["Content-Length"]),len(body))
        with self.assertRaises(ValueError): json_response(float("nan"))
