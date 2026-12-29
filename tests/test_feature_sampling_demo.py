import unittest
from examples.feature_sampling_demo import prepare_demo


class DemoTests(unittest.TestCase):
    def test_split_and_transform(self):
        result = prepare_demo()
        train, test = result["train_indices"], result["test_indices"]
        self.assertEqual(sorted(train+test), list(range(6)))
        self.assertFalse(set(train)&set(test))
        self.assertEqual(len(test),2)
        self.assertEqual(len(result["train_features"]),4)
        self.assertEqual(len(result["test_features"]),2)
        lower, upper = result["clip_bounds"]
        self.assertEqual((lower, upper), (min([12,9,13,15,20,22][i] for i in train),max([12,9,13,15,20,22][i] for i in train)))
        self.assertTrue(all(lower<=row[-1]<=upper for row in result["test_features"]))
        self.assertEqual(result, prepare_demo())
