import unittest
from backend_utils.readiness import check_readiness
class ReadinessTests(unittest.TestCase):
    def test_aggregate_and_timing(self):
        ticks=iter([0,.01,.02,.05])
        result=check_readiness({"db":lambda:True,"cache":lambda:False},clock=lambda:next(ticks))
        self.assertFalse(result.ready)
        self.assertEqual(result.document()["checks"]["db"]["elapsed_ms"],10)
        self.assertEqual(result.document()["checks"]["cache"]["elapsed_ms"],30)
    def test_exceptions_redacted(self):
        def fail(): raise RuntimeError("private credentials")
        result=check_readiness({"db":fail})
        self.assertFalse(result.ready)
        self.assertNotIn("private",str(result.document()))
        self.assertTrue(check_readiness({}).ready)
