"""Return tree nodes whose removal leaves no component larger than n/2."""
def tree_centroids(nodes, edges):
    adjacency = {node:[] for node in nodes}
    n = len(adjacency)
    count = 0
    for u,v in edges:
        if u not in adjacency or v not in adjacency or u == v:
            raise ValueError("invalid tree edge")
        adjacency[u].append(v)
        adjacency[v].append(u)
        count += 1
    if n == 0:
        return []
    if count != n-1:
        raise ValueError("tree must have n-1 edges")
    root = next(iter(adjacency))
    parent = {}
    order = [root]
    seen = {root}
    for u in order:
        for v in adjacency[u]:
            if v in seen:
                continue
            parent[v] = u
            seen.add(v)
            order.append(v)
    if len(order) != n:
        raise ValueError("tree must be connected")
    sizes = dict.fromkeys(adjacency,1)
    largest = dict.fromkeys(adjacency,0)
    for u in reversed(order):
        largest[u] = max(largest[u], n-sizes[u])
        if u != root:
            p = parent[u]
            sizes[p] += sizes[u]
            largest[p] = max(largest[p],sizes[u])
    return [u for u in adjacency if largest[u]*2 <= n]
