import unittest
from backend_utils.safe_filename import safe_filename
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(safe_filename("report.csv"),"report.csv")
        with self.assertRaises(ValueError): safe_filename("../x")
