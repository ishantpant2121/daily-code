import unittest
from backend_utils.problem import problem
class ProblemTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(problem(404), {"type":"about:blank","status":404,"title":"Not Found"})
    def test_extensions(self):
        self.assertEqual(problem(422,detail="bad input",extensions={"field":"id"})["field"],"id")
        with self.assertRaises(ValueError): problem(422,extensions={"detail":"override"})
    def test_invalid_status(self):
        for status in (200,600,True):
            with self.assertRaises(ValueError): problem(status)
