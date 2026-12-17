import io
import json
import logging
import unittest
from backend_utils.json_log import JsonFormatter
class LogTests(unittest.TestCase):
    def test_context_and_line_safety(self):
        stream=io.StringIO(); handler=logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger=logging.Logger("test"); logger.addHandler(handler)
        logger.warning("first\nsecond",extra={"request_id":"abc","secret":"never"})
        self.assertEqual(len(stream.getvalue().splitlines()),1)
        result=json.loads(stream.getvalue())
        self.assertEqual(result["request_id"],"abc")
        self.assertEqual(result["message"],"first\nsecond")
        self.assertNotIn("secret",result)
    def test_exception_type_only(self):
        record=logging.LogRecord("x",40,"",1,"operation failed",(),None)
        try: raise ValueError("private")
        except ValueError:
            import sys
            record.exc_info=sys.exc_info()
        text=JsonFormatter().format(record)
        self.assertEqual(json.loads(text)["exception_type"],"ValueError")
        self.assertNotIn("private",text)
