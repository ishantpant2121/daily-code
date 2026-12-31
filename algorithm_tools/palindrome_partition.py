"""O(n^2) dynamic program returning a partition with the fewest pieces."""
def minimum_palindrome_partition(text):
    n=len(text)
    pal=[[False]*n for _ in range(n)]
    for span in range(1,n+1):
        for start in range(n-span+1):
            end=start+span-1
            pal[start][end]= text[start]==text[end] and (span<3 or pal[start+1][end-1])
    cost=[0]+[n+1]*n
    previous=[0]*(n+1)
    for end in range(1,n+1):
        for start in range(end):
            if pal[start][end-1] and cost[start]+1<cost[end]:
                cost[end]=cost[start]+1
                previous[end]=start
    pieces=[]
    end=n
    while end:
        start=previous[end]
        pieces.append(text[start:end])
        end=start
    return pieces[::-1]
