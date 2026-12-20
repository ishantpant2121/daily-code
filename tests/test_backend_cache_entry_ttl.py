import unittest
from backend_utils.ttl_cache import TTLCache


class CacheTests(unittest.TestCase):
    def test_mixed_lifetimes_and_replacement(self):
        now = [0]
        cache = TTLCache(3, 10, clock=lambda: now[0])
        cache.put("short", 1, ttl=2)
        cache.put("default", 2)
        cache.put("long", 3, ttl=20)
        now[0] = 2
        self.assertIsNone(cache.get("short"))
        self.assertEqual(cache.get("default"), 2)
        cache.put("default", 4, ttl=1)
        now[0] = 3
        self.assertIsNone(cache.get("default"))
        self.assertEqual(cache.get("long"), 3)
        for duration in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cache.put("long", 9, ttl=duration)
        self.assertEqual(cache.get("long"), 3)
