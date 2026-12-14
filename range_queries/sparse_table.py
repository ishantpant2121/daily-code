class RangeMinimum:
    """Immutable range minimum with O(1) half-open queries."""
    def __init__(self, values):
        self.levels = [list(values)]
        self.n = len(self.levels[0])
        width = 2
        while width <= self.n:
            previous = self.levels[-1]
            half = width // 2
            self.levels.append([min(previous[i], previous[i+half])
                                for i in range(self.n-width+1)])
            width *= 2

    def query(self, left, right):
        if not 0 <= left < right <= self.n:
            raise IndexError((left, right))
        k = (right-left).bit_length()-1
        row = self.levels[k]
        return min(row[left], row[right-(1<<k)])
