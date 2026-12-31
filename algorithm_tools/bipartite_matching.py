"""Match left nodes to distinct right nodes using iterative augmenting paths."""
from collections import deque

def maximum_matching(graph):
    adjacency = {u:tuple(vs) for u,vs in graph.items()}
    left_to_right, right_to_left = {},{}
    for start in adjacency:
        if start in left_to_right:
            continue
        queue = deque([start])
        seen_left, seen_right = {start},set()
        parent = {}
        found = None
        while queue and found is None:
            u = queue.popleft()
            for v in adjacency[u]:
                if v in seen_right:
                    continue
                seen_right.add(v)
                parent[v] = u
                if v not in right_to_left:
                    found = (v,)
                    break
                matched = right_to_left[v]
                if matched not in seen_left:
                    seen_left.add(matched)
                    queue.append(matched)
        if found is None:
            continue
        v = found[0]
        while True:
            u = parent[v]
            previous = left_to_right.get(u)
            already_matched = u in left_to_right
            left_to_right[u] = v
            right_to_left[v] = u
            if not already_matched:
                break
            v = previous
    return left_to_right
