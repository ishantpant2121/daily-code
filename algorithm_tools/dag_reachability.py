"""Propagate reachable nodes in reverse topological order."""
from collections import deque

def dag_reachability(graph):
    adjacency = {node: tuple(dict.fromkeys(neighbors)) for node,neighbors in graph.items()}
    for neighbors in tuple(adjacency.values()):
        for neighbor in neighbors:
            adjacency.setdefault(neighbor,())
    indegree = dict.fromkeys(adjacency,0)
    for neighbors in adjacency.values():
        for neighbor in neighbors:
            indegree[neighbor] += 1
    queue = deque(node for node in adjacency if indegree[node] == 0)
    order=[]
    while queue:
        node=queue.popleft()
        order.append(node)
        for neighbor in adjacency[node]:
            indegree[neighbor] -= 1
            if not indegree[neighbor]:
                queue.append(neighbor)
    if len(order) != len(adjacency):
        raise ValueError("graph must be acyclic")
    result = {node:set() for node in adjacency}
    for node in reversed(order):
        for neighbor in adjacency[node]:
            result[node].add(neighbor)
            result[node].update(result[neighbor])
    return result
