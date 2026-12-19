import unittest
from backend_utils.bearer_token import bearer_token
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(bearer_token("bearer abc=="),"abc==")
        with self.assertRaises(ValueError): bearer_token("Basic abc")
