import unittest
from backend_utils.json_body import parse_request

class JsonUnicodeTests(unittest.TestCase):
    def test_reject_lone_surrogates_nested_values_and_keys(self):
        for raw in (br'{"a":"\ud800"}', br'{"x":[{"\udfff": 2}]}'):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "Unicode"):
                parse_request(raw)

    def test_surrogate_pair_decodes_to_valid_scalar(self):
        self.assertEqual(parse_request(br'{"a":"\ud83d\ude00"}'), {"a": "\U0001f600"})
