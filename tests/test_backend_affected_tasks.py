import unittest
from backend_utils.task_graph import affected_tasks

class AffectedTaskTests(unittest.TestCase):
    def test_transitive_selection_and_stable_order(self):
        tasks = {"compile": ["source"], "package": ["compile"], "docs": [],
                 "source": [], "tests": ["compile", "docs"]}
        self.assertEqual(affected_tasks(tasks, ["source"]), ["source", "compile", "package", "tests"])
        self.assertEqual(affected_tasks(tasks, ["docs"]), ["docs", "tests"])
        self.assertEqual(affected_tasks(tasks, []), [])

    def test_unknown_or_invalid_graph(self):
        with self.assertRaisesRegex(ValueError, "unknown changed"):
            affected_tasks({"a": []}, ["missing"])
        with self.assertRaisesRegex(ValueError, "cyclic"):
            affected_tasks({"a": ["a"]}, [])
