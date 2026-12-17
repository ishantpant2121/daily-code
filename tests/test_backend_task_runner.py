import unittest
from backend_utils.task_runner import run_tasks
class RunnerTests(unittest.TestCase):
    def test_failure_propagation(self):
        def fail(): raise RuntimeError("broken")
        result = run_tasks({"a":fail,"b":self.fail,"c":lambda:42,"d":self.fail},
                           {"a":[],"b":["a"],"c":[],"d":["b"]})
        self.assertEqual([result[k].status for k in ["a","b","c","d"]],
                         ["failed","skipped","success","skipped"])
        self.assertEqual(result["c"].value,42)
    def test_prevalidation(self):
        with self.assertRaises(ValueError): run_tasks({"a":self.fail},{"a":["a"]})
        with self.assertRaises(ValueError): run_tasks({"a":self.fail},{})
