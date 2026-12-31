"""Count ordered index selections, not distinct textual values."""
def count_subsequence_occurrences(source,target):
    pattern=tuple(target)
    counts=[1]+[0]*len(pattern)
    for token in source:
        for j in range(len(pattern),0,-1):
            if token==pattern[j-1]:
                counts[j]+=counts[j-1]
    return counts[-1]
