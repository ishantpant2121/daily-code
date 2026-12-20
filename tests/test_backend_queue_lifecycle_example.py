import unittest
from examples.queue_lifecycle import run_demo


class QueueLifecycleExampleTests(unittest.TestCase):
    def test_example_retries_and_acknowledges(self):
        self.assertEqual(run_demo(), (1, 2, 0))
