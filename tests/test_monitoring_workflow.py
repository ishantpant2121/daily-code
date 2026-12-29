import unittest
from examples.monitoring_workflow import monitor_cohorts

class MonitoringWorkflowTests(unittest.TestCase):
    def test_complete_series_and_missing_cohorts(self):
        result=monitor_cohorts({"a":[10,12,14,16],"b":[None,None],"c":[1,None]},
                               {"a":[18,20],"b":[None,2],"c":[1,1]})
        self.assertEqual(result["a"]["ks"],1)
        self.assertEqual(result["a"]["wasserstein"],6)
        self.assertEqual(result["a"]["mase"],1.5)
        self.assertIsNone(result["b"]["ks"])
        self.assertEqual(result["b"]["reference_missing"],1)
        self.assertIsNone(result["c"]["mase"])
    def test_validation(self):
        with self.assertRaises(ValueError):
            monitor_cohorts({"a":[1]},{"b":[2]})
        with self.assertRaises(ValueError):
            monitor_cohorts({"a":[float("inf")]},{"a":[2]})
