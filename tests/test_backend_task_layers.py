import unittest
from backend_utils.task_graph import task_layers

class TaskLayersTests(unittest.TestCase):
    def test_independent_work_and_longest_dependency_chain(self):
        tasks = {"release": ["build", "test"], "test": ["build"], "build": ["prepare"],
                 "prepare": [], "lint": [], "report": ["lint"]}
        self.assertEqual(task_layers(tasks), [["lint", "prepare"], ["build", "report"],
                                             ["test"], ["release"]])

    def test_generator_dependencies_and_cycles(self):
        self.assertEqual(task_layers({"a": iter([]), "b": iter(["a", "a"])}), [["a"], ["b"]])
        self.assertEqual(task_layers({}), [])
        with self.assertRaises(ValueError):
            task_layers({"a": ["b"], "b": ["a"]})
