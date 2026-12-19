import unittest
from backend_utils.request_validation import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(validate_request("POST","/x",[("Content-Length","2")])["length"],2)
        with self.assertRaises(ValueError): validate_request("POST","/x",[("Transfer-Encoding","chunked")])
