import unittest
from backend_utils.basic_credentials import basic_credentials
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(basic_credentials("Basic dTpw"),("u","p"))
        with self.assertRaises(ValueError): basic_credentials("Basic !!!")
