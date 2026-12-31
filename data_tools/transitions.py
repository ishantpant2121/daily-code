"""Estimate first-order transitions, with optional missing-state breaks."""
from collections import Counter, defaultdict

def transition_counts(states, *, break_on_none=False):
    counts = defaultdict(Counter)
    sentinel = object()
    previous = sentinel
    for state in states:
        if break_on_none and state is None:
            previous = sentinel
            continue
        if previous is not sentinel:
            counts[previous][state] += 1
        previous = state
    return {state: dict(row) for state,row in counts.items()}

def transition_probabilities(states, *, break_on_none=False):
    counts = transition_counts(states,break_on_none=break_on_none)
    return {state: {target: n / sum(row.values()) for target,n in row.items()}
            for state,row in counts.items()}
