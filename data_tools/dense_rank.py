"""Dense rank: equal scores share rank; next distinct score has next rank."""
from collections import defaultdict
import math

def grouped_dense_rank(rows, *, group, score, descending=True):
    records = list(rows)
    groups = defaultdict(list)
    for index, row in enumerate(records):
        value = float(row[score])
        if not math.isfinite(value):
            raise ValueError("score must be finite")
        groups[row[group]].append((value,index))
    ranks = [0] * len(records)
    for entries in groups.values():
        entries.sort(key=lambda item:item[0], reverse=descending)
        previous, rank = None, 0
        for value, index in entries:
            if rank == 0 or value != previous:
                rank += 1
            ranks[index] = rank
            previous = value
    return ranks
