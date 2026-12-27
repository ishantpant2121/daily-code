from collections import deque

def window_maximum(values, width):
    """Return maximum of each full window in linear time."""
    if type(width) is not int or width < 1:
        raise ValueError("positive integer width required")
    queue = deque()
    result = []
    for i, value in enumerate(values):
        while queue and queue[0][0] <= i-width:
            queue.popleft()
        while queue and queue[-1][1] <= value:
            queue.pop()
        queue.append((i,value))
        if i >= width-1:
            result.append(queue[0][1])
    return result


def window_distinct_counts(values, width):
    """Return distinct counts for full windows in O(n) time and O(width) space."""
    if type(width) is not int or width < 1:
        raise ValueError("positive integer width required")
    counts = {}
    window = deque()
    result = []
    for value in values:
        window.append(value)
        counts[value] = counts.get(value, 0) + 1
        if len(window) > width:
            outgoing = window.popleft()
            counts[outgoing] -= 1
            if counts[outgoing] == 0:
                del counts[outgoing]
        if len(window) == width:
            result.append(len(counts))
    return result
