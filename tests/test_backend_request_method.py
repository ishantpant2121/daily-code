import unittest
from backend_utils.request_method import request_method
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(request_method("GET"),"GET")
        with self.assertRaises(ValueError): request_method("GET\n")
