import hashlib
import unittest

class IdempotencyStore:
    """Sequential, in-memory reference; not suitable for concurrent requests."""
    def __init__(self):
        self.records={}
    def execute(self,key,body,operation):
        digest=hashlib.sha256(body).digest()
        if key in self.records:
            previous,result=self.records[key]
            if previous!=digest:
                raise ValueError("key reused with different payload")
            return result
        result=operation()
        self.records[key]=(digest,result)
        return result

class IdempotencyTests(unittest.TestCase):
    def test_replay(self):
        store=IdempotencyStore()
        self.assertEqual(store.execute("a",b"x",lambda: 3),3)
        self.assertEqual(store.execute("a",b"x",self.fail),3)
        with self.assertRaises(ValueError):
            store.execute("a",b"y",self.fail)
