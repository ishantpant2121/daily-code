import unittest
from trees import TreeNode, lowest_common_ancestor

class AncestorTests(unittest.TestCase):
    def test_identity_and_ancestor_relationship(self):
        a,b = TreeNode(7),TreeNode(7)
        left = TreeNode(7,a,b)
        root = TreeNode(7,left,TreeNode(7))
        self.assertIs(lowest_common_ancestor(root,a,b),left)
        self.assertIs(lowest_common_ancestor(root,a,left),left)
        self.assertIs(lowest_common_ancestor(root,a,a),a)
        self.assertIs(lowest_common_ancestor(root,a,root.right),root)
    def test_absent_node(self):
        root = TreeNode(1)
        self.assertIsNone(lowest_common_ancestor(root,root,TreeNode(1)))
