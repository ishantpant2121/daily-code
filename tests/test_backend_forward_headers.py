import unittest
from backend_utils.forward_headers import end_to_end_headers

class ForwardHeaderTests(unittest.TestCase):
    def test_connection_options_and_repeated_fields(self):
        incoming = [("Connection", "X-Private, Keep-Alive"), ("X-Private", "secret"),
                    ("Keep-Alive", "timeout=1"), ("Transfer-Encoding", "chunked"),
                    ("Set-Cookie", "a=1"), ("set-cookie", "b=2"), ("X-Other", "ok")]
        self.assertEqual(end_to_end_headers(incoming),
                         [("set-cookie", "a=1"), ("set-cookie", "b=2"), ("x-other", "ok")])

    def test_malformed_connection_options(self):
        for value in ("bad name", "keep-alive,,x", "x: y"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                end_to_end_headers([("Connection", value)])
