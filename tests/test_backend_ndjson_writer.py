import io
import unittest
from backend_utils.ndjson import RecordError, iter_records, write_records

class NDJSONWriterTests(unittest.TestCase):
    def test_roundtrip_generator(self):
        stream = io.BytesIO()
        records = [{"a": "é\n"}, {"b": [1, True]}]
        self.assertEqual(write_records(stream, iter(records)), 2)
        self.assertEqual(list(iter_records(io.BytesIO(stream.getvalue()))), records)

    def test_invalid_record_reports_line_and_keeps_valid_prefix(self):
        stream = io.BytesIO()
        with self.assertRaises(RecordError) as caught:
            write_records(stream, [{"a": 1}, {1: "a", "1": "b"}])
        self.assertEqual(caught.exception.line, 2)
        self.assertEqual(stream.getvalue(), b'{"a":1}\n')
        with self.assertRaises(RecordError):
            write_records(io.BytesIO(), [{"a": 1}], max_bytes=4)
