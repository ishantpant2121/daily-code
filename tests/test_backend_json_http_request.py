import unittest
from backend_utils.json_http_request import parse_json_http_request, JsonRequest

class JsonHttpRequestTests(unittest.TestCase):
    def test_request_metadata_and_body(self):
        result = parse_json_http_request("PATCH", "/items/1?notify=1",
            [("Content-Type", "application/merge-patch+json; charset=UTF-8"), ("Content-Length", "7")],
            [b'{"a":', b'1}'])
        self.assertEqual(result, JsonRequest("PATCH", "/items/1", "notify=1", {"a": 1}))

    def test_header_errors_precede_reading(self):
        def chunks():
            self.fail("body read before validating headers")
            yield b"{}"
        for fields in ([], [("Content-Type", "text/plain")],
                       [("Content-Type", "application/json; charset=latin-1")],
                       [("Content-Type", "application/json"), ("Content-Length", "999")],
                       [("Content-Type", "application/json"), ("Transfer-Encoding", "chunked")],
                       [("Content-Type", "application/json"), ("Content-Type", "application/json")]):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                parse_json_http_request("POST", "/", fields, chunks(), limit=10)

    def test_truncated_body(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            parse_json_http_request("POST", "/", [("Content-Type", "application/json"),
                                                    ("Content-Length", "3")], [b"{}"])
