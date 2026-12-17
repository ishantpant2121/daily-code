import unittest
from backend_utils.task_graph import plan_tasks
class GraphTests(unittest.TestCase):
    def test_stable_order(self):
        self.assertEqual(plan_tasks({"deploy":["test","build"],"test":["build"],"lint":[],"build":[]}),
                         ["build","lint","test","deploy"])
        self.assertEqual(plan_tasks({}),[])
    def test_missing_and_cycles(self):
        with self.assertRaisesRegex(ValueError,"unknown"): plan_tasks({"a":["b"]})
        for tasks in [{"a":["a"]},{"a":["b"],"b":["a"]}]:
            with self.assertRaisesRegex(ValueError,"cyclic"): plan_tasks(tasks)
