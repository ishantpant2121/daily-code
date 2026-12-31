"""Sweep event boundaries to calculate positive coverage lengths."""
from collections import Counter

def coverage_histogram(intervals):
    events=Counter()
    for start,end in intervals:
        if type(start) is not int or type(end) is not int or end<start:
            raise ValueError("intervals require ordered integer endpoints")
        if start==end:
            continue
        events[start]+=1
        events[end]-=1
    covered=Counter()
    previous=None
    active=0
    for t in sorted(events):
        if previous is not None and active:
            covered[active]+=t-previous
        active+=events[t]
        previous=t
    return dict(covered)
