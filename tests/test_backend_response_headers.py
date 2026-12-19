import unittest
from backend_utils.response_headers import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(download_headers("x.csv","text/csv",3)["Content-Length"],"3")
