"""Binary-search partition in the shorter sorted input; assumes sorted data."""
def median_sorted_sequences(first,second):
    if len(first)>len(second):
        first,second=second,first
    m,n=len(first),len(second)
    if m+n==0:
        raise ValueError("at least one element required")
    left_size=(m+n+1)//2
    low,high=0,m
    while low<=high:
        i=(low+high)//2
        j=left_size-i
        a_left=first[i-1] if i else float("-inf")
        a_right=first[i] if i<m else float("inf")
        b_left=second[j-1] if j else float("-inf")
        b_right=second[j] if j<n else float("inf")
        if a_left>b_right:
            high=i-1
        elif b_left>a_right:
            low=i+1
        else:
            left=max(a_left,b_left)
            if (m+n)%2:
                return left
            right=min(a_right,b_right)
            return left/2+right/2
    raise ValueError("inputs must be sorted")
