"""Monotone stack returns next greater index, or None if no such value."""
def circular_next_greater(values):
    sequence=list(values)
    n=len(sequence)
    result=[None]*n
    stack=[]
    for i in range(2*n):
        j=i%n
        while stack and sequence[stack[-1]]<sequence[j]:
            result[stack.pop()]=j
        if i<n:
            stack.append(j)
    return result
