import unittest
from backend_utils.redirect_policy import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(local_redirect("/home"),"/home")
        with self.assertRaises(ValueError): local_redirect("/%2fhost")

    def test_noncanonical_or_unsafe_escapes(self):
        for value in ("/%5cfoo", "/foo%0d%0a", "/foo%7f", "/%ff", "/%", "/%a",
                      "/%2Fexample.test", "/\\example.test"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_redirect(value)
        self.assertEqual(local_redirect("/search?q=hello%20world"), "/search?q=hello%20world")
