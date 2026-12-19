import unittest
from backend_utils.redirect_policy import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(local_redirect("/home"),"/home")
        with self.assertRaises(ValueError): local_redirect("/%2fhost")
