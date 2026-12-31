"""Dynamic programming over cells sorted by decreasing numeric value."""
import math

def longest_increasing_grid_path(grid):
    rows = [list(row) for row in grid]
    if not rows:
        return 0
    height,width = len(rows),len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("grid must be rectangular")
    if any(not math.isfinite(x) for row in rows for x in row):
        raise ValueError("grid values must be finite")
    dp = [[1]*width for _ in rows]
    cells=sorted(((i,j) for i in range(height) for j in range(width)),
                 key=lambda cell: rows[cell[0]][cell[1]],reverse=True)
    best=0
    for i,j in cells:
        for di,dj in ((-1,0),(1,0),(0,-1),(0,1)):
            ni,nj=i+di,j+dj
            if 0<=ni<height and 0<=nj<width and rows[ni][nj]>rows[i][j]:
                dp[i][j]=max(dp[i][j],1+dp[ni][nj])
        best=max(best,dp[i][j])
    return best
