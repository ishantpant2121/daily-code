from datetime import datetime, timedelta, timezone
import unittest
from backend_utils.http_date import http_date, not_modified_since

class ModifiedSinceTests(unittest.TestCase):
    def test_http_seconds_and_offsets(self):
        instant = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        stamp = http_date(instant)
        self.assertTrue(not_modified_since(stamp, instant + timedelta(microseconds=900000)))
        self.assertFalse(not_modified_since(stamp, instant + timedelta(seconds=1)))
        self.assertTrue(not_modified_since(stamp, instant.astimezone(timezone(timedelta(hours=5)))))

    def test_malformed_and_naive(self):
        self.assertFalse(not_modified_since("not a date", datetime.now(timezone.utc)))
        with self.assertRaises(ValueError):
            not_modified_since("not a date", datetime(2026, 1, 1))
