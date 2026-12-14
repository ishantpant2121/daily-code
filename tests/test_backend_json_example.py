import json
import unittest

def parse_request(raw, limit=65536):
    if len(raw)>limit:
        raise ValueError("body too large")
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key]=value
        return result
    def reject(value):
        raise ValueError("nonfinite number")
    result=json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)
    if not isinstance(result,dict):
        raise ValueError("expected object")
    return result

class RequestTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_request(b'{"x":1}'),{"x":1})
    def test_invalid(self):
        for raw in (b'[]',b'{"x":1,"x":2}',b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                parse_request(raw)
    def test_limit(self):
        with self.assertRaises(ValueError):
            parse_request(b'{}',1)
