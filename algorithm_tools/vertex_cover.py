"""Konig's theorem: return separate left/right minimum-cover sets."""
from collections import deque
from .bipartite_matching import maximum_matching

def minimum_vertex_cover(graph):
    adjacency = {u:tuple(neighbors) for u,neighbors in graph.items()}
    matching = maximum_matching(adjacency)
    inverse = {v:u for u,v in matching.items()}
    seen_left = set(adjacency) - matching.keys()
    seen_right = set()
    queue = deque(seen_left)
    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if (u in matching and matching[u] == v) or v in seen_right:
                continue
            seen_right.add(v)
            if v in inverse and inverse[v] not in seen_left:
                candidate = inverse[v]
                seen_left.add(candidate)
                queue.append(candidate)
    return set(adjacency)-seen_left, seen_right
