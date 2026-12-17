from datetime import datetime, timezone
import unittest
from backend_utils.retry_after import retry_after
class RetryAfterTests(unittest.TestCase):
    def setUp(self): self.now=datetime(2026,1,1,tzinfo=timezone.utc)
    def test_seconds_and_cap(self):
        self.assertEqual(retry_after(" 8 ",now=self.now),8)
        self.assertEqual(retry_after("999",now=self.now,maximum=20),20)
    def test_dates(self):
        self.assertEqual(retry_after("Thu, 01 Jan 2026 00:00:10 GMT",now=self.now),10)
        self.assertEqual(retry_after("Wed, 31 Dec 2025 23:59:00 GMT",now=self.now),0)
    def test_invalid(self):
        for value in ("-1","abc","1.5","1"*129):
            with self.assertRaises(ValueError): retry_after(value,now=self.now)
