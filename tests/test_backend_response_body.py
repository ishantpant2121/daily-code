import unittest
from backend_utils.response_body import permits_body
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertFalse(permits_body("HEAD",200))
        self.assertFalse(permits_body("GET",204))
        self.assertTrue(permits_body("GET",200))
