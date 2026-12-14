import hashlib
import unittest

def etag(body):
    return '"'+hashlib.sha256(body).hexdigest()+'"'

def matches(header, body):
    expected=etag(body)
    return any(part.strip() in ("*",expected,"W/"+expected) for part in header.split(","))

class EtagTests(unittest.TestCase):
    def test_match(self):
        self.assertTrue(matches("W/"+etag(b"abc"),b"abc"))
        self.assertTrue(matches("*",b"abc"))
        self.assertFalse(matches(etag(b"xyz"),b"abc"))
