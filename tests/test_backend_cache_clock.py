import unittest
from backend_utils.ttl_cache import TTLCache


class CacheTests(unittest.TestCase):
    def test_invalid_clock_does_not_change_existing_entries(self):
        now = [0.0]
        cache = TTLCache(2, 5, clock=lambda: now[0])
        cache.put("first", 1)
        for invalid in (float("nan"), float("inf"), -float("inf"), 1e308):
            now[0] = invalid
            with self.assertRaises(ValueError):
                cache.put("new", 2)
        now[0] = 1
        self.assertEqual(cache.get("first"), 1)
        self.assertEqual(len(cache), 1)

    def test_reads_reject_invalid_time(self):
        cache = TTLCache(2, 5, clock=lambda: float("nan"))
        with self.assertRaises(ValueError):
            cache.get("x")
        with self.assertRaises(ValueError):
            len(cache)
