import unittest
from trees import TreeNode, tree_diameter

class DiameterTests(unittest.TestCase):
    def test_diameter_does_not_need_root(self):
        root = TreeNode(0, TreeNode(1, TreeNode(2,TreeNode(3)),TreeNode(4,TreeNode(5))))
        self.assertEqual(tree_diameter(root),4)
    def test_deep_and_empty_tree(self):
        root = TreeNode(0)
        current = root
        for i in range(2000):
            current.right = TreeNode(i)
            current = current.right
        self.assertEqual(tree_diameter(root),2000)
        self.assertEqual(tree_diameter(None),0)
