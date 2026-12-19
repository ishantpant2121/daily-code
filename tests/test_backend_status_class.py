import unittest
from backend_utils.status_class import status_class
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(status_class(503),"server_error")
        with self.assertRaises(ValueError): status_class(99)
