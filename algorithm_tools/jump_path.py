"""Each nonnegative integer gives maximum forward jump from that position."""
def minimum_jump_path(jumps):
    values=list(jumps)
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("jump lengths must be nonnegative integers")
    n=len(values)
    if n==0:
        return []
    parents=[None]*n
    discovered=0
    current=0
    while current<=discovered and discovered<n-1:
        end=min(n-1,current+values[current])
        for target in range(discovered+1,end+1):
            parents[target]=current
        discovered=max(discovered,end)
        current+=1
    if discovered<n-1:
        return None
    path=[]
    node=n-1
    while node is not None:
        path.append(node)
        node=parents[node]
    return path[::-1]
