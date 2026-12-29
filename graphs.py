"""BFS, DFS, shortest paths, and topological ordering."""

from collections import deque
from heapq import heappop, heappush
from itertools import count
import math
from numbers import Real

from union_find import DisjointSet


def _validated_weight(value, *, allow_negative):
    """Convert an edge weight to a finite float and enforce its sign policy."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("edge weights must be real numbers")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError("edge weights must be finite real numbers") from None
    if not math.isfinite(number):
        raise ValueError("edge weights must be finite real numbers")
    if not allow_negative and number < 0:
        raise ValueError("edge weights must be non-negative")
    return number


def _add_finite_cost(current, increment, algorithm):
    """Add two finite costs without silently producing an infinite result."""
    total = current + increment
    if not math.isfinite(total):
        raise OverflowError(
            f"{algorithm} accumulated cost exceeds finite floating-point range"
        )
    return total


def bfs(graph, start):
    seen = {start}
    queue = deque([start])
    output = []
    while queue:
        node = queue.popleft()
        output.append(node)
        for neighbor in graph.get(node, []):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return output


def dfs(graph, start):
    seen = set()
    stack = [start]
    output = []
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        output.append(node)
        stack.extend(reversed(tuple(graph.get(node, ()))))
    return output


def dijkstra(graph, start):
    validated_graph = {
        node: [
            (neighbor, _validated_weight(weight, allow_negative=False))
            for neighbor, weight in edges
        ]
        for node, edges in graph.items()
    }
    sequence = count()
    distances = {start: 0.0}
    heap = [(0.0, next(sequence), start)]
    while heap:
        distance, _, node = heappop(heap)
        if distance != distances.get(node):
            continue
        for neighbor, weight in validated_graph.get(node, ()):
            candidate = _add_finite_cost(distance, weight, "Dijkstra")
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                heappush(heap, (candidate, next(sequence), neighbor))
    return distances


def topological_sort(graph):
    """Return a topological ordering of a directed acyclic graph.

    Nodes may appear only as neighbors; they are included as sink vertices.
    The input is not modified. Duplicate edges are handled correctly.

    Raises:
        ValueError: If the directed graph contains a cycle.

    Time: O(V + E) | Auxiliary space: O(V + E).
    """
    graph = {node: tuple(neighbors) for node, neighbors in graph.items()}
    indegree = {}
    for node, neighbors in graph.items():
        indegree.setdefault(node, 0)
        for neighbor in neighbors:
            indegree[neighbor] = indegree.get(neighbor, 0) + 1

    ready = deque(
        node for node, degree in indegree.items() if degree == 0
    )
    order = []

    while ready:
        node = ready.popleft()
        order.append(node)
        for neighbor in graph.get(node, ()):
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                ready.append(neighbor)

    if len(order) != len(indegree):
        raise ValueError("graph contains a cycle")
    return order


def connected_components(graph):
    """Return connected components of an undirected adjacency mapping.

    Vertices that occur only in neighbor lists are included as well.
    """
    graph = {node: tuple(neighbors) for node, neighbors in graph.items()}
    nodes = list(graph)
    known = set(nodes)
    for neighbors in graph.values():
        for neighbor in neighbors:
            if neighbor not in known:
                known.add(neighbor)
                nodes.append(neighbor)

    visited = set()
    components = []
    for start in nodes:
        if start in visited:
            continue
        visited.add(start)
        stack = [start]
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in graph.get(node, ()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def dijkstra_path(graph, start, goal):
    """Return (distance, path) for the cheapest route, or None if unreachable.

    Edge weights must be finite, real, and non-negative. A sequence counter
    keeps heap entries comparable even when node labels use different types.
    """
    validated_graph = {
        node: [
            (neighbor, _validated_weight(weight, allow_negative=False))
            for neighbor, weight in edges
        ]
        for node, edges in graph.items()
    }
    sequence = count()
    distances = {start: 0.0}
    previous = {}
    heap = [(0.0, next(sequence), start)]

    while heap:
        distance, _, node = heappop(heap)
        if distance != distances.get(node):
            continue
        if node == goal:
            break

        for neighbor, weight in validated_graph.get(node, ()):
            candidate = _add_finite_cost(distance, weight, "Dijkstra path")
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                previous[neighbor] = node
                heappush(heap, (candidate, next(sequence), neighbor))

    if goal not in distances:
        return None

    path = [goal]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    return distances[goal], path


def kruskal_mst(nodes, edges):
    """Return (total_weight, selected_edges) for a connected weighted graph.

    Nodes are supplied explicitly so isolated vertices are not lost. Edges
    are (source, destination, weight) tuples. Finite negative weights are
    supported. Unknown endpoints and disconnected graphs raise ValueError.
    """
    nodes = list(dict.fromkeys(nodes))
    edges = [
        (source, destination, _validated_weight(weight, allow_negative=True))
        for source, destination, weight in edges
    ]
    positions = {node: index for index, node in enumerate(nodes)}
    for source, destination, _ in edges:
        if source not in positions or destination not in positions:
            raise ValueError("edge references an unknown node")

    if not nodes:
        return 0, []

    sets = DisjointSet(len(nodes))
    selected = []
    total_weight = 0.0
    for source, destination, weight in sorted(edges, key=lambda edge: edge[2]):
        if source == destination:
            continue
        if sets.union(positions[source], positions[destination]):
            selected.append((source, destination, weight))
            total_weight = _add_finite_cost(total_weight, weight, "Kruskal MST")
            if len(selected) == len(nodes) - 1:
                break

    if len(selected) != len(nodes) - 1:
        raise ValueError("graph is disconnected")
    return total_weight, selected


def prim_mst(graph, start=None):
    """Return (total_weight, selected_edges) for an undirected connected graph.

    The graph maps each node to (neighbor, weight) pairs. Finite negative
    weights are supported. A sequence counter prevents heap comparisons
    between unrelated node-label types.
    """
    adjacency = {
        node: [
            (neighbor, _validated_weight(weight, allow_negative=True))
            for neighbor, weight in neighbors
        ]
        for node, neighbors in graph.items()
    }
    nodes = list(adjacency)
    known = set(nodes)
    for neighbors in adjacency.values():
        for neighbor, _ in neighbors:
            if neighbor not in known:
                known.add(neighbor)
                nodes.append(neighbor)

    if not nodes:
        return 0, []
    if start is None:
        start = nodes[0]
    if start not in known:
        raise ValueError("start node is not in the graph")

    sequence = count()
    visited = {start}
    heap = []
    for neighbor, weight in adjacency.get(start, ()):
        heappush(heap, (weight, next(sequence), start, neighbor))

    selected = []
    total_weight = 0.0
    while heap and len(visited) < len(nodes):
        weight, _, source, destination = heappop(heap)
        if destination in visited:
            continue
        visited.add(destination)
        selected.append((source, destination, weight))
        total_weight = _add_finite_cost(total_weight, weight, "Prim MST")
        for neighbor, edge_weight in adjacency.get(destination, ()):
            if neighbor not in visited:
                heappush(
                    heap,
                    (edge_weight, next(sequence), destination, neighbor),
                )

    if len(visited) != len(nodes):
        raise ValueError("graph is disconnected")
    return total_weight, selected


def bellman_ford(graph, start):
    """Return shortest distances from start, supporting negative edge weights.

    Unreachable vertices are omitted, matching dijkstra(). A reachable
    negative-weight cycle raises ValueError. Edge weights must be finite real
    numbers. Time: O(V * E); auxiliary space: O(V + E).
    """
    nodes = list(graph)
    known = set(nodes)
    edges = []
    for source, neighbors in graph.items():
        for destination, weight in neighbors:
            if destination not in known:
                known.add(destination)
                nodes.append(destination)
            edges.append(
                (source, destination, _validated_weight(weight, allow_negative=True))
            )
    if start not in known:
        nodes.append(start)
        known.add(start)

    distances = {start: 0.0}
    for _ in range(max(0, len(nodes) - 1)):
        updated = False
        for source, destination, weight in edges:
            if source not in distances:
                continue
            candidate = _add_finite_cost(distances[source], weight, "Bellman-Ford")
            if candidate < distances.get(destination, float("inf")):
                distances[destination] = candidate
                updated = True
        if not updated:
            break

    for source, destination, weight in edges:
        if (
            source in distances
            and _add_finite_cost(
                distances[source], weight, "Bellman-Ford"
            ) < distances.get(destination, float("inf"))
        ):
            raise ValueError("graph contains a reachable negative-weight cycle")
    return distances


def floyd_warshall(graph):
    """Return all-pairs shortest distances for a directed weighted graph.

    The result includes every vertex pair; unreachable pairs have infinity.
    Finite negative edges are supported, but any negative cycle raises
    ValueError. Node order follows first appearance in the input mapping and
    its neighbor lists. Time: O(V^3); space: O(V^2).
    """
    graph = {node: tuple(neighbors) for node, neighbors in graph.items()}
    nodes = list(graph)
    known = set(nodes)
    for neighbors in graph.values():
        for neighbor, _ in neighbors:
            if neighbor not in known:
                known.add(neighbor)
                nodes.append(neighbor)

    distances = {
        source: {destination: float("inf") for destination in nodes}
        for source in nodes
    }
    for node in nodes:
        distances[node][node] = 0.0

    for source, neighbors in graph.items():
        for destination, weight in neighbors:
            numeric_weight = _validated_weight(weight, allow_negative=True)
            if numeric_weight < distances[source][destination]:
                distances[source][destination] = numeric_weight

    for middle in nodes:
        for source in nodes:
            first_leg = distances[source][middle]
            if math.isinf(first_leg):
                continue
            for destination in nodes:
                second_leg = distances[middle][destination]
                if math.isinf(second_leg):
                    continue
                candidate = _add_finite_cost(first_leg, second_leg, "Floyd-Warshall")
                if candidate < distances[source][destination]:
                    distances[source][destination] = candidate

    if any(distances[node][node] < 0 for node in nodes):
        raise ValueError("graph contains a negative-weight cycle")
    return distances


def strongly_connected_components(graph):
    """Return strongly connected components of a directed graph.

    Vertices appearing only in neighbor lists are included. The iterative
    Kosaraju traversal avoids Python recursion-depth limits. Component and
    vertex order follow the input's insertion order where possible.
    Time: O(V + E); auxiliary space: O(V + E).
    """
    graph = {node: tuple(neighbors) for node, neighbors in graph.items()}
    nodes = list(graph)
    known = set(nodes)
    for neighbors in graph.values():
        for neighbor in neighbors:
            if neighbor not in known:
                known.add(neighbor)
                nodes.append(neighbor)

    adjacency = {node: list(graph.get(node, ())) for node in nodes}
    visited = set()
    finish_order = []

    for root in nodes:
        if root in visited:
            continue
        visited.add(root)
        stack = [(root, iter(adjacency[root]))]
        while stack:
            node, neighbors = stack[-1]
            try:
                neighbor = next(neighbors)
            except StopIteration:
                finish_order.append(node)
                stack.pop()
            else:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append((neighbor, iter(adjacency[neighbor])))

    reverse_graph = {node: [] for node in nodes}
    for source, neighbors in adjacency.items():
        for destination in neighbors:
            reverse_graph[destination].append(source)

    assigned = set()
    components = []
    for root in reversed(finish_order):
        if root in assigned:
            continue
        assigned.add(root)
        stack = [root]
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in reverse_graph[node]:
                if neighbor not in assigned:
                    assigned.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def bfs_shortest_path(graph, start, goal):
    """Return (hop count, vertex path) or (None, []) if unreachable."""
    parents = {start: start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = [node]
            while node != start:
                node = parents[node]
                path.append(node)
            path.reverse()
            return len(path) - 1, path
        for neighbor in graph.get(node, ()):
            if neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
    return None, []


def bipartite_coloring(graph):
    """Return a two-color dictionary, or None when any component is non-bipartite.

    Each listed edge is treated as undirected, including neighbor-only vertices.
    """
    adjacency = {node: set() for node in graph}
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            adjacency[node].add(neighbor)
            adjacency.setdefault(neighbor, set()).add(node)
    colors = {}
    for start in adjacency:
        if start in colors:
            continue
        colors[start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if neighbor not in colors:
                    colors[neighbor] = 1 - colors[node]
                    queue.append(neighbor)
                elif colors[neighbor] == colors[node]:
                    return None
    return colors


def dag_shortest_paths(graph, start):
    """Return reachable distances in a weighted DAG in O(V + E) time.

    Negative edges are allowed; cycles and nonfinite weights are rejected,
    including in disconnected components.
    """
    adjacency = {
        node: [(neighbor, _validated_weight(weight, allow_negative=True))
               for neighbor, weight in edges]
        for node, edges in graph.items()
    }
    adjacency.setdefault(start, [])
    order = topological_sort({node: [neighbor for neighbor, _ in edges]
                              for node, edges in adjacency.items()})
    distance = {start: 0.0}
    for node in order:
        if node not in distance:
            continue
        for neighbor, weight in adjacency.get(node, ()):
            candidate = _add_finite_cost(distance[node], weight, "DAG shortest paths")
            if candidate < distance.get(neighbor, math.inf):
                distance[neighbor] = candidate
    return distance


def zero_one_bfs(graph, start):
    """Return shortest distances on a graph with integer edge costs 0 or 1."""
    adjacency = {}
    for node, edges in graph.items():
        items = list(edges)
        if any(type(weight) is not int or weight not in (0, 1) for _, weight in items):
            raise ValueError("edge weights must be 0 or 1")
        adjacency[node] = items
    distances = {start: 0}
    queue = deque([(start, 0)])
    while queue:
        node, distance = queue.popleft()
        if distance != distances[node]:
            continue
        for neighbor, weight in adjacency.get(node, ()):
            candidate = distance + weight
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                if weight:
                    queue.append((neighbor, candidate))
                else:
                    queue.appendleft((neighbor, candidate))
    return distances


def multi_source_distances(graph, sources):
    """Find minimum unweighted directed distance from any supplied source."""
    distances = {}
    queue = deque()
    for source in sources:
        if source not in distances:
            distances[source] = 0
            queue.append(source)
    while queue:
        node = queue.popleft()
        for neighbor in graph.get(node, ()):
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def shortest_path_counts(graph, start):
    """Return (distance, path-count) per reachable node in an unweighted graph.

    Repeated edges between the same vertices count as one vertex transition.
    """
    distances = {start: 0}
    ways = {start: 1}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in dict.fromkeys(graph.get(node, ())):
            next_distance = distances[node] + 1
            if neighbor not in distances:
                distances[neighbor] = next_distance
                ways[neighbor] = 0
                queue.append(neighbor)
            if distances[neighbor] == next_distance:
                ways[neighbor] += ways[node]
    return {node: (distance, ways[node]) for node, distance in distances.items()}


def undirected_cuts(nodes, edges):
    """Return (bridge edges, articulation nodes) using iterative low-link DFS.

    Undirected edges are distinct instances, so parallel edges prevent bridges.
    Neighbor-only vertices and self-loops are supported.
    """
    names=dict.fromkeys(nodes)
    edges=[tuple(edge) for edge in edges]
    for a,b in edges:
        names.setdefault(a,None)
        names.setdefault(b,None)
    names=list(names)
    ids={name:i for i,name in enumerate(names)}
    adj=[[] for _ in names]
    for eid,(a,b) in enumerate(edges):
        u,v=ids[a],ids[b]
        adj[u].append((v,eid))
        adj[v].append((u,eid))
    discovered=[-1]*len(names)
    low=[-1]*len(names)
    parent=[-1]*len(names)
    parent_edge=[-1]*len(names)
    children=[0]*len(names)
    clock=0
    bridges=set()
    cuts=set()
    for root in range(len(names)):
        if discovered[root]>=0:
            continue
        discovered[root]=low[root]=clock
        clock+=1
        stack=[(root,iter(adj[root]))]
        while stack:
            u,neighbors=stack[-1]
            entry=next(neighbors,None)
            if entry is None:
                stack.pop()
                p=parent[u]
                if p<0:
                    if children[u]>1:
                        cuts.add(u)
                else:
                    low[p]=min(low[p],low[u])
                    if low[u]>discovered[p]:
                        bridges.add(parent_edge[u])
                    if parent[p]>=0 and low[u]>=discovered[p]:
                        cuts.add(p)
                continue
            v,eid=entry
            if eid==parent_edge[u]:
                continue
            if discovered[v]<0:
                parent[v]=u
                parent_edge[v]=eid
                children[u]+=1
                discovered[v]=low[v]=clock
                clock+=1
                stack.append((v,iter(adj[v])))
            else:
                low[u]=min(low[u],discovered[v])
    return [e for i,e in enumerate(edges) if i in bridges],[name for i,name in enumerate(names) if i in cuts]


def eulerian_trail(edges):
    """Return a path using each undirected edge exactly once, or None if impossible.

    Parallel edges and self-loops are legitimate distinct edges. No edges returns [].
    """
    adjacency={}
    total=0
    for eid,(a,b) in enumerate(edges):
        adjacency.setdefault(a,[]).append((b,eid))
        adjacency.setdefault(b,[]).append((a,eid))
        total+=1
    if not total:
        return []
    odd=[node for node,neighbors in adjacency.items() if len(neighbors)%2]
    if len(odd) not in (0,2):
        return None
    start=odd[0] if odd else next(iter(adjacency))
    used=set()
    path=[]
    stack=[start]
    while stack:
        node=stack[-1]
        neighbors=adjacency[node]
        while neighbors and neighbors[-1][1] in used:
            neighbors.pop()
        if neighbors:
            next_node,eid=neighbors.pop()
            used.add(eid)
            stack.append(next_node)
        else:
            path.append(stack.pop())
    return path[::-1] if len(used)==total else None


def dag_longest_path(graph,start,goal):
    """Return maximum-weight directed DAG path (cost,path) or None if unreachable."""
    adjacency={node:[(v,_validated_weight(w,allow_negative=True)) for v,w in edges]
               for node,edges in graph.items()}
    adjacency.setdefault(start,[])
    order=topological_sort({u:[v for v,_ in edges] for u,edges in adjacency.items()})
    costs={start:0.0}
    predecessor={}
    for u in order:
        if u not in costs:
            continue
        for v,w in adjacency.get(u,()):
            candidate=_add_finite_cost(costs[u],w,"DAG longest path")
            if v not in costs or candidate>costs[v]:
                costs[v]=candidate
                predecessor[v]=u
    if goal not in costs:
        return None
    path=[goal]
    while path[-1]!=start:
        path.append(predecessor[path[-1]])
    return costs[goal],path[::-1]
