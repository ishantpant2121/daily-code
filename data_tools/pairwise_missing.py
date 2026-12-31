"""Correlation matrix with per-pair deletion of None observations."""
import math
import statistics

def pairwise_correlation(columns):
    names = list(columns)
    converted = {}
    length = None
    for name in names:
        values = [None if v is None else float(v) for v in columns[name]]
        if any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError("observations must be finite")
        if length is not None and len(values) != length:
            raise ValueError("columns must have equal length")
        length = len(values)
        converted[name] = values
    result = {name:{} for name in names}
    for i,left in enumerate(names):
        for right in names[i:]:
            pairs = [(a,b) for a,b in zip(converted[left],converted[right])
                     if a is not None and b is not None]
            n = len(pairs)
            corr = None
            if n >= 2:
                a,b = zip(*pairs)
                try:
                    corr = statistics.correlation(a,b)
                except statistics.StatisticsError:
                    pass
            result[left][right] = result[right][left] = (n,corr)
    return result
