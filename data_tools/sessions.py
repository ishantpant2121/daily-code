"""Group nondecreasing integer event times into activity sessions."""
def session_ranges(timestamps, max_gap):
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer")
    sessions = []
    start = previous = None
    count = 0
    for t in timestamps:
        if type(t) is not int:
            raise ValueError("timestamps must be integers")
        if previous is not None and t < previous:
            raise ValueError("timestamps must be nondecreasing")
        if previous is None or t - previous > max_gap:
            if count:
                sessions.append((start, previous, count))
            start, count = t, 0
        previous = t
        count += 1
    if count:
        sessions.append((start, previous, count))
    return sessions
