import json
import unittest
from backend_utils.problem import problem_response

class ProblemResponseTests(unittest.TestCase):
    def test_status_media_type_and_exact_length(self):
        status, body, headers = problem_response(422, detail="invalid résumé", extensions={"field": "name"})
        self.assertEqual(status, 422)
        self.assertEqual(json.loads(body)["status"], 422)
        self.assertEqual(json.loads(body)["field"], "name")
        self.assertEqual(headers["Content-Type"], "application/problem+json")
        self.assertEqual(headers["Content-Length"], str(len(body)))
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_extension_cannot_override_status(self):
        with self.assertRaises(ValueError):
            problem_response(400, extensions={"status": 200})
