"""Heap-based selection and k-way merging."""

from heapq import heappop, heappush


def kth_largest(values, k):
    """Return the k-th largest value from an iterable using O(k) space.

    The input is consumed once and is not sorted or materialized. The running
    time is O(n log k), making the function suitable for one-shot streams.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    smallest_of_largest = []
    for value in values:
        heappush(smallest_of_largest, value)
        if len(smallest_of_largest) > k:
            heappop(smallest_of_largest)

    if len(smallest_of_largest) < k:
        raise ValueError("k exceeds the number of values")
    return smallest_of_largest[0]


def merge_sorted_lists(lists):
    """Merge sorted input sequences into one sorted list.

    Uses a min heap with one active entry per input sequence. Inputs must
    already be sorted in ascending order.
    """
    heap = []
    for list_index, values in enumerate(lists):
        if values:
            heappush(heap, (values[0], list_index, 0))

    merged = []
    while heap:
        value, list_index, value_index = heappop(heap)
        merged.append(value)
        next_index = value_index + 1
        if next_index < len(lists[list_index]):
            heappush(
                heap,
                (lists[list_index][next_index], list_index, next_index),
            )
    return merged


def merge_sorted_iterables(iterables):
    """Yield sorted values lazily, retaining one value per active sorted source.

    Sources must already be sorted; equal values follow source-index order.
    """
    heap = []
    for index, source in enumerate(iterables):
        iterator = iter(source)
        try:
            value = next(iterator)
        except StopIteration:
            continue
        heappush(heap, (value, index, iterator))
    while heap:
        value, index, iterator = heappop(heap)
        yield value
        try:
            next_value = next(iterator)
        except StopIteration:
            continue
        heappush(heap, (next_value, index, iterator))


def smallest_covering_range(streams):
    """Return narrowest inclusive range containing one item from each sorted stream.

    Inputs are finite nondecreasing integer streams; ties choose smaller lower bound.
    Return None for zero streams or any empty stream.
    """
    heap=[]
    maximum=None
    for index,stream in enumerate(streams):
        iterator=iter(stream)
        try:
            value=next(iterator)
        except StopIteration:
            return None
        if type(value) is not int:
            raise ValueError("stream values must be integers")
        heappush(heap,(value,index,iterator))
        maximum=value if maximum is None else max(maximum,value)
    if not heap:
        return None
    best=(heap[0][0],maximum)
    while heap:
        value,index,iterator=heappop(heap)
        candidate=(value,maximum)
        if (candidate[1]-candidate[0],candidate[0])<(best[1]-best[0],best[0]):
            best=candidate
        try:
            next_value=next(iterator)
        except StopIteration:
            break
        if type(next_value) is not int or next_value<value:
            raise ValueError("stream values must be nondecreasing integers")
        maximum=max(maximum,next_value)
        heappush(heap,(next_value,index,iterator))
    return best
