import unittest
from backend_utils.cursor import CursorCodec
class CursorTests(unittest.TestCase):
    def setUp(self): self.codec=CursorCodec(b"x"*32)
    def test_roundtrip_and_scope(self):
        token=self.codec.encode(42,"items?tag=é")
        self.assertEqual(self.codec.decode(token,"items?tag=é"),42)
        with self.assertRaises(ValueError): self.codec.decode(token,"other")
    def test_tamper_and_key(self):
        token=self.codec.encode(42,"items")
        tampered=("B" if token[0]=="A" else "A")+token[1:]
        for value in (tampered,token+"=",token+"." ,"x"*1501):
            with self.assertRaises(ValueError): self.codec.decode(value,"items")
        with self.assertRaises(ValueError): CursorCodec(b"y"*32).decode(token,"items")
    def test_invalid_input(self):
        with self.assertRaises(ValueError): CursorCodec(b"short")
        with self.assertRaises(ValueError): self.codec.encode(-1,"items")
