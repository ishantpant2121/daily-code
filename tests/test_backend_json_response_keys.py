import json
import unittest
from backend_utils.json_response import json_response

class JsonResponseKeyTests(unittest.TestCase):
    def test_rejects_implicit_key_conversion_nested(self):
        for value in ({1: "a", "1": "b"}, [{"data": {False: "no"}}]):
            with self.assertRaises(ValueError):
                json_response(value)

    def test_shared_dict_is_valid_but_cycle_rejected(self):
        child = {"é": 1}
        body, headers = json_response([child, child])
        self.assertEqual(json.loads(body), [child, child])
        self.assertEqual(headers["Content-Length"], str(len(body)))
        child["self"] = child
        with self.assertRaises(ValueError):
            json_response(child)
