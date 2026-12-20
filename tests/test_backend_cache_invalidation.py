import unittest
from backend_utils.ttl_cache import TTLCache


class CacheTests(unittest.TestCase):
    def test_invalidate_and_clear(self):
        now = [0]
        cache = TTLCache(3, 5, clock=lambda: now[0])
        cache.put("nullable", None)
        cache.put("other", 2)
        self.assertTrue(cache.invalidate("nullable"))
        self.assertFalse(cache.invalidate("nullable"))
        self.assertEqual(cache.get("other"), 2)
        now[0] = 5
        self.assertFalse(cache.invalidate("other"))
        cache.put("new", 3)
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.get("new", "miss"), "miss")
