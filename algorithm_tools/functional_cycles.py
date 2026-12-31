"""Find cycles of a partial successor mapping. None denotes termination."""
def successor_cycles(successors):
    if None in successors:
        raise ValueError("None is reserved as the terminal successor")
    if any(v is not None and v not in successors for v in successors.values()):
        raise ValueError("successor must be a known node or None")
    complete, cycles = set(), []
    for start in successors:
        if start in complete:
            continue
        path, positions = [],{}
        node = start
        while node is not None and node not in complete and node not in positions:
            positions[node] = len(path)
            path.append(node)
            node = successors[node]
        if node in positions:
            cycles.append(path[positions[node]:])
        complete.update(path)
    return cycles
