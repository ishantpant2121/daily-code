import base64
import binascii
import unittest

def encode_cursor(offset):
    if type(offset) is not int or not 0<=offset<=2**63-1:
        raise ValueError("invalid offset")
    return base64.urlsafe_b64encode(offset.to_bytes(8,"big")).decode("ascii")

def decode_cursor(cursor):
    try:
        raw=base64.b64decode(cursor,altchars=b"-_",validate=True)
    except (ValueError,binascii.Error,TypeError) as exc:
        raise ValueError("invalid cursor") from exc
    if len(raw)!=8:
        raise ValueError("invalid cursor length")
    offset=int.from_bytes(raw,"big")
    if encode_cursor(offset)!=cursor:
        raise ValueError("noncanonical cursor")
    return offset

class CursorTests(unittest.TestCase):
    def test_roundtrip(self):
        for offset in (0,1,100,2**63-1):
            self.assertEqual(decode_cursor(encode_cursor(offset)),offset)
    def test_bad(self):
        with self.assertRaises(ValueError):
            decode_cursor("bad!")
