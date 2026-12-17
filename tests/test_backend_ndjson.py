import io
import unittest
from backend_utils.ndjson import iter_records, RecordError
class NDJSONTests(unittest.TestCase):
    def test_valid_records(self):
        self.assertEqual(list(iter_records(io.BytesIO(b'{"a":1}\r\n\n{}'))),[{"a":1},{}])
    def test_line_and_bound(self):
        for raw,number in [(b'{}\n[]\n',2),(b' ' * 100,1)]:
            with self.assertRaises(RecordError) as err:
                list(iter_records(io.BytesIO(raw),max_bytes=10))
            self.assertEqual(err.exception.line,number)
    def test_exact_limit_with_crlf(self):
        self.assertEqual(list(iter_records(io.BytesIO(b'{}\r\n'),max_bytes=2)),[{}])
