import unittest
from backend_utils.ttl_cache import TTLCache
class CacheTests(unittest.TestCase):
    def test_lru_and_expiration(self):
        now=[0]
        c=TTLCache(2,3,clock=lambda:now[0])
        c.put("a",1); c.put("b",2)
        self.assertEqual(c.get("a"),1)
        c.put("c",3)
        self.assertIsNone(c.get("b"))
        now[0]=3
        self.assertEqual(len(c),0)
    def test_replace_and_none(self):
        now=[0]; c=TTLCache(1,3,clock=lambda:now[0])
        c.put("a",1); now[0]=2; c.put("a",None); now[0]=4
        self.assertIsNone(c.get("a","missing"))
        self.assertEqual(len(c),1)
    def test_invalid(self):
        with self.assertRaises(ValueError): TTLCache(0,3)
