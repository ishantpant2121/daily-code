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


def lowest_common_ancestor(root, first, second):
    """Return the common ancestor node, or None if either node is absent.

    Nodes are distinguished by identity, so duplicate values are harmless.
    """
    if root is None or first is None or second is None:
        return None
    parents = {id(root): None}
    stack = [root]
    while stack and (id(first) not in parents or id(second) not in parents):
        node = stack.pop()
        for child in (node.left, node.right):
            if child is not None and id(child) not in parents:
                parents[id(child)] = node
                stack.append(child)
    if id(first) not in parents or id(second) not in parents:
        return None
    ancestors = set()
    while first is not None:
        ancestors.add(id(first))
        first = parents[id(first)]
    while id(second) not in ancestors:
        second = parents[id(second)]
    return second
