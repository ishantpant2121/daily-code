import unittest
from backend_utils.http_date import http_date, parse_http_date
class Tests(unittest.TestCase):
    def test_behavior(self):
        from datetime import datetime, timezone
        value=datetime(2026,1,1,tzinfo=timezone.utc)
        self.assertEqual(parse_http_date(http_date(value)),value)
        with self.assertRaises(ValueError): http_date(datetime(2026,1,1))
