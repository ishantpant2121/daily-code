import unittest
from backend_utils.etag import entity_tag, not_modified
class ETagTests(unittest.TestCase):
    def test_hash_and_weak(self):
        tag = entity_tag(b"abc")
        self.assertEqual(tag,entity_tag(b"abc"))
        self.assertNotEqual(tag,entity_tag(b"abcd"))
        self.assertTrue(not_modified('"other", W/'+tag,tag))
    def test_quoted_comma(self):
        self.assertTrue(not_modified('"a,b", "c"','"a,b"'))
        self.assertFalse(not_modified('"c", invalid','"c"'))
        self.assertFalse(not_modified('"c",','"c"'))
    def test_wildcard(self):
        self.assertTrue(not_modified('*','"c"'))
        self.assertFalse(not_modified('*',None))
