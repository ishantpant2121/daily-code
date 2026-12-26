import unittest
from backend_utils.set_cookie import set_cookie

class SetCookieTests(unittest.TestCase):
    def test_defaults_and_deletion(self):
        self.assertEqual(set_cookie("__Host-session", "abc"),
                         "__Host-session=abc; Path=/; SameSite=Lax; Secure; HttpOnly")
        self.assertIn("Max-Age=0", set_cookie("session", "", max_age=0))
        self.assertNotIn("Domain", set_cookie("session", "x"))

    def test_security_constraints(self):
        for kwargs in ({"same_site": "None", "secure": False}, {"path": "/x; Domain=example"},
                       {"max_age": True}, {"path": "/x\r\ny"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                set_cookie("session", "x", **kwargs)
        with self.assertRaises(ValueError):
            set_cookie("__Host-session", "x", path="/auth")
        with self.assertRaises(ValueError):
            set_cookie("__Secure-session", "x", secure=False)
