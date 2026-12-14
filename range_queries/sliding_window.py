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
