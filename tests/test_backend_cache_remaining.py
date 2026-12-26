import unittest
from backend_utils.ttl_cache import TTLCache

class CacheRemainingTests(unittest.TestCase):
    def test_expiration_and_null_value(self):
        now = [10]
        cache = TTLCache(2, 5, clock=lambda: now[0])
        cache.put("a", None)
        now[0] = 12
        self.assertEqual(cache.get_with_ttl("a"), (None, 3))
        now[0] = 15
        self.assertIsNone(cache.get_with_ttl("a"))

    def test_read_updates_recency_and_uses_override(self):
        cache = TTLCache(2, 5, clock=lambda: 0)
        cache.put("a", 1, ttl=10)
        cache.put("b", 2)
        self.assertEqual(cache.get_with_ttl("a"), (1, 10))
        cache.put("c", 3)
        self.assertIsNone(cache.get_with_ttl("b"))
