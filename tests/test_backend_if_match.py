import unittest
from backend_utils.etag import if_match, not_modified

class IfMatchTests(unittest.TestCase):
    def test_requires_strong_match(self):
        self.assertTrue(if_match('"b", "a,b"', '"a,b"'))
        self.assertFalse(if_match('W/"a"', '"a"'))
        self.assertFalse(if_match('"a"', 'W/"a"'))
        self.assertTrue(not_modified('W/"a"', '"a"'))

    def test_wildcard_and_malformed_lists(self):
        self.assertTrue(if_match("*", 'W/"a"'))
        self.assertFalse(if_match("*", None))
        for header in ('"a",', '"a", broken', '*, "a"', '\n"a"'):
            self.assertFalse(if_match(header, '"a"'))
        with self.assertRaises(ValueError):
            if_match("*", "invalid")
