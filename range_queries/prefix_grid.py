class PrefixGrid:
    """Immutable rectangular grid with half-open rectangle sums."""
    def __init__(self, rows):
        rows = [list(row) for row in rows]
        self.height = len(rows)
        self.width = len(rows[0]) if rows else 0
        if any(len(row) != self.width for row in rows):
            raise ValueError("ragged grid")
        self.sums = [[0]*(self.width+1) for _ in range(self.height+1)]
        for i,row in enumerate(rows,1):
            for j,value in enumerate(row,1):
                self.sums[i][j] = value+self.sums[i-1][j]+self.sums[i][j-1]-self.sums[i-1][j-1]

    def query(self, top, left, bottom, right):
        if not (0<=top<=bottom<=self.height and 0<=left<=right<=self.width):
            raise IndexError("invalid rectangle")
        s=self.sums
        return s[bottom][right]-s[top][right]-s[bottom][left]+s[top][left]
