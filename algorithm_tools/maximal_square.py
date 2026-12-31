"""Return maximum all-true square side length, not its area."""
def largest_square_side(matrix):
    width = None
    previous = []
    best = 0
    for raw in matrix:
        row = list(raw)
        if width is None:
            width=len(row)
            previous=[0]*(width+1)
        if len(row) != width:
            raise ValueError("matrix must be rectangular")
        current=[0]*(width+1)
        for j,value in enumerate(row,1):
            if value not in (0,1):
                raise ValueError("matrix cells must be binary")
            if value:
                current[j] = 1 + min(previous[j],current[j-1],previous[j-1])
                best=max(best,current[j])
        previous=current
    return best
