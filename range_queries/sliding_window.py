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


def shortest_subarray_at_least(values, target):
    """Return shortest nonempty integer subarray with sum >= target, or None.

    Negative values are supported. The monotonic prefix deque takes O(n) time.
    """
    if type(target) is not int:
        raise ValueError("target must be an integer")
    prefix = 0
    candidates = deque([(0,0)])
    best = None
    for index, value in enumerate(values, 1):
        if type(value) is not int:
            raise ValueError("values must be integers")
        prefix += value
        while candidates and prefix - candidates[0][1] >= target:
            left, _ = candidates.popleft()
            length = index-left
            best = length if best is None else min(best,length)
        while candidates and prefix <= candidates[-1][1]:
            candidates.pop()
        candidates.append((index,prefix))
    return best


def count_subarrays_with_sum(values, target):
    """Count nonempty contiguous integer subarrays with a given sum in O(n) time."""
    from collections import defaultdict
    if type(target) is not int:
        raise ValueError("target must be an integer")
    frequencies = defaultdict(int,{0:1})
    prefix = total = 0
    for value in values:
        if type(value) is not int:
            raise ValueError("values must be integers")
        prefix += value
        total += frequencies[prefix-target]
        frequencies[prefix] += 1
    return total


def count_subarrays_at_most_distinct(values, limit):
    """Count nonempty contiguous subarrays containing at most limit distinct values."""
    from collections import deque, Counter
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    if not limit:
        return 0
    window = deque()
    counts = Counter()
    total = 0
    for value in values:
        window.append(value)
        counts[value] += 1
        while len(counts) > limit:
            first = window.popleft()
            counts[first] -= 1
            if not counts[first]:
                del counts[first]
        total += len(window)
    return total
