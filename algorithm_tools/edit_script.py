"""Return (operation, source token, target token) triples in alignment order."""
def edit_script(source,target):
    a,b=tuple(source),tuple(target)
    m,n=len(a),len(b)
    dp=[[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0]=i
    for j in range(n+1): dp[0][j]=j
    for i in range(1,m+1):
        for j in range(1,n+1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,
                         dp[i-1][j-1]+(a[i-1]!=b[j-1]))
    result=[]
    i,j=m,n
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(a[i-1]!=b[j-1]):
            result.append(("equal" if a[i-1]==b[j-1] else "replace",a[i-1],b[j-1]))
            i,j=i-1,j-1
        elif i and dp[i][j]==dp[i-1][j]+1:
            result.append(("delete",a[i-1],None))
            i-=1
        else:
            result.append(("insert",None,b[j-1]))
            j-=1
    return result[::-1]
