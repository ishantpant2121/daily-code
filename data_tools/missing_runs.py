"""Report half-open intervals of missing observations; None is the default."""
def missing_runs(values, *, is_missing=lambda value: value is None):
    start = None
    length = 0
    runs = []
    for i, value in enumerate(values):
        length = i + 1
        if is_missing(value):
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, length))
    return runs
