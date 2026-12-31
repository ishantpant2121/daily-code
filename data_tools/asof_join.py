"""Backward as-of join: preserve left order, never use future reference data."""
from bisect import bisect_right
from collections import defaultdict

def backward_asof(left, right, *, time, group=None, tolerance=None):
    if tolerance is not None and tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    groups = defaultdict(list)
    for row in right:
        groups[row[group] if group else None].append((row[time], dict(row)))
    for records in groups.values():
        records.sort(key=lambda item: item[0])
    keys = {g: [t for t, _ in records] for g, records in groups.items()}
    output = []
    for row in left:
        g = row[group] if group else None
        t = row[time]
        i = bisect_right(keys.get(g, []), t) - 1
        match = None
        if i >= 0:
            rt, record = groups[g][i]
            if tolerance is None or t - rt <= tolerance:
                match = dict(record)
        output.append((dict(row), match))
    return output
