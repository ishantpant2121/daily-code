import unittest
from backend_utils.content_type import parse_content_type, media_type

class ContentTypeParametersTests(unittest.TestCase):
    def test_quoted_delimiters_and_escapes(self):
        self.assertEqual(parse_content_type('Text/Plain; Charset=UTF-8; x="a; b\\"c"'),
                         ("text/plain", {"charset": "UTF-8", "x": 'a; b"c'}))
        self.assertEqual(media_type("application/json"), "application/json")

    def test_rejects_malformed_or_ambiguous_parameters(self):
        for value in ("text/plain;", "text/plain; x", 'text/plain; x="abc',
                      "text/plain; A=x; a=y", "text/plain; a=x\r\nInjected: y",
                      "text/plain junk"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_content_type(value)
