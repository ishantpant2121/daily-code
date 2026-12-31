"""Fill internal None runs with linear interpolation; leave edge gaps intact."""
import math

def interpolate_internal(values):
    result = [None if value is None else float(value) for value in values]
    if any(value is not None and not math.isfinite(value) for value in result):
        raise ValueError("observations must be finite")
    previous = None
    for i, right in enumerate(result):
        if right is None:
            continue
        if previous is not None:
            left = result[previous]
            distance = i - previous
            for j in range(previous + 1, i):
                weight = (j - previous) / distance
                result[j] = left * (1 - weight) + right * weight
        previous = i
    return result
