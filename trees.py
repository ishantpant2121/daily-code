"""Binary tree traversals."""
from collections import deque
from dataclasses import dataclass
@dataclass(slots=True)
class TreeNode:
    value:int
    left:"TreeNode | None"=None
    right:"TreeNode | None"=None
def preorder(root):
    if root is None:return []
    out=[]; stack=[root]
    while stack:
        n=stack.pop(); out.append(n.value)
        if n.right:stack.append(n.right)
        if n.left:stack.append(n.left)
    return out
def inorder(root):
    out=[]; stack=[]; cur=root
    while cur or stack:
        while cur:stack.append(cur); cur=cur.left
        cur=stack.pop(); out.append(cur.value); cur=cur.right
    return out
def level_order(root):
    if root is None:return []
    q=deque([root]); levels=[]
    while q:
        row=[]
        for _ in range(len(q)):
            n=q.popleft(); row.append(n.value)
            if n.left:q.append(n.left)
            if n.right:q.append(n.right)
        levels.append(row)
    return levels


def tree_diameter(root):
    """Return the longest path length in edges in a binary tree.

    Uses an iterative postorder traversal and assumes an acyclic tree.
    """
    if root is None:
        return 0
    height = {}
    diameter = 0
    stack = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            left = height.pop(id(node.left), 0)
            right = height.pop(id(node.right), 0)
            height[id(node)] = 1 + max(left, right)
            diameter = max(diameter, left + right)
        else:
            stack.append((node, True))
            if node.right is not None:
                stack.append((node.right, False))
            if node.left is not None:
                stack.append((node.left, False))
    return diameter
