import unittest
from backend_utils.cookies import parse_cookies

class CookieParserTests(unittest.TestCase):
    def test_multiple_fields_and_opaque_values(self):
        self.assertEqual(parse_cookies([("Cookie", 'a="hello"; b=x=y'), ("cookie", "c=%2F")]),
                         {"a":"hello", "b":"x=y", "c":"%2F"})
        self.assertEqual(parse_cookies([]), {})

    def test_invalid_or_ambiguous_cookie_fields(self):
        for text in ("a=1; a=2", "a=not valid", "a=bad,other", "a", 'a="bad',
                     "a=bad\\value", "a=x;"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_cookies([("Cookie", text)])
