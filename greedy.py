"""Greedy scheduling and fractional knapsack."""

from fractions import Fraction


def activity_selection(activities):
    """Select the maximum number of non-overlapping intervals.

    Accepts any iterable of (start, finish) pairs, including one-shot
    generators. Intervals are treated as half-open at their finish time.
    """
    activities = list(activities)
    if any(not start < finish for start, finish in activities):
        raise ValueError("invalid interval")

    selected = []
    for activity in sorted(activities, key=lambda item: (item[1], item[0])):
        if not selected or activity[0] >= selected[-1][1]:
            selected.append(activity)
    return selected


def fractional_knapsack(items, capacity):
    """Return the maximum value obtainable with fractional item selection.

    Accepts any iterable of (value, weight) pairs, including one-shot
    generators. Items must have non-negative values and positive weights.
    """
    items = list(items)
    if capacity < 0 or any(value < 0 or weight <= 0 for value, weight in items):
        raise ValueError("invalid item or capacity")

    # Exact ratios avoid overflow, underflow and misordered densities.
    remaining = Fraction(capacity)
    total = Fraction(0)
    exact_items = [(Fraction(value), Fraction(weight)) for value, weight in items]
    for value, weight in sorted(
        exact_items, key=lambda item: item[0] / item[1], reverse=True
    ):
        taken = min(weight, remaining)
        total += value * taken / weight
        remaining -= taken
        if remaining <= 0:
            break
    try:
        return float(total)
    except OverflowError:
        return float("inf")



def merge_intervals(intervals):
    """Merge overlapping or touching intervals and return them in order.

    Each interval is a (start, end) pair with start <= end. Touching intervals
    such as (1, 3) and (3, 5) are merged into (1, 5). The input is not mutated.
    """
    normalized = []
    for interval in intervals:
        try:
            start, end = interval
        except (TypeError, ValueError) as exc:
            raise ValueError("each interval must contain exactly two values") from exc
        if not start <= end:
            raise ValueError("interval start cannot exceed its end")
        normalized.append((start, end))

    merged = []
    for start, end in sorted(normalized, key=lambda item: (item[0], item[1])):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
    return merged


def minimum_interval_removals(intervals):
    """Return the fewest removals needed for non-overlapping intervals."""
    intervals = list(intervals)
    return len(intervals) - len(activity_selection(intervals))


def minimum_meeting_rooms(intervals):
    """Return peak simultaneous half-open intervals in O(n log n) time."""
    from heapq import heappop, heappush
    items = list(intervals)
    if any(not start < end for start, end in items):
        raise ValueError("each meeting must start before its end")
    endings = []
    peak = 0
    for start, end in sorted(items):
        while endings and endings[0] <= start:
            heappop(endings)
        heappush(endings,end)
        peak = max(peak,len(endings))
    return peak


def interval_intersections(first, second):
    """Intersect unions of arbitrary closed intervals, retaining point intersections."""
    left = merge_intervals(first)
    right = merge_intervals(second)
    i = j = 0
    output = []
    while i < len(left) and j < len(right):
        start = max(left[i][0],right[j][0])
        end = min(left[i][1],right[j][1])
        if start <= end:
            output.append((start,end))
        if left[i][1] < right[j][1]:
            i += 1
        elif left[i][1] > right[j][1]:
            j += 1
        else:
            i += 1
            j += 1
    return output
