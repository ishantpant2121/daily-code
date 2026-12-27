class FenwickTree:
    """Zero-based point additions and half-open prefix sums."""
    def __init__(self, size: int):
        if size < 0:
            raise ValueError("negative size")
        self.size = size
        self.tree = [0] * (size + 1)

    def add(self, index: int, delta: int) -> None:
        if not 0 <= index < self.size:
            raise IndexError(index)
        index += 1
        while index <= self.size:
            self.tree[index] += delta
            index += index & -index

    def prefix(self, end: int) -> int:
        if not 0 <= end <= self.size:
            raise IndexError(end)
        total = 0
        while end:
            total += self.tree[end]
            end -= end & -end
        return total


    @classmethod
    def from_values(cls, values):
        """Build directly from integer values in O(n) time."""
        items = list(values)
        if any(type(value) is not int for value in items):
            raise ValueError("values must be integers")
        result = cls(len(items))
        for index, value in enumerate(items, 1):
            result.tree[index] += value
            parent = index + (index & -index)
            if parent <= result.size:
                result.tree[parent] += result.tree[index]
        return result

    def range_sum(self, left, right):
        """Return [left, right) sum using two O(log n) prefix queries."""
        if type(left) is not int or type(right) is not int or not 0 <= left <= right <= self.size:
            raise IndexError((left, right))
        return self.prefix(right) - self.prefix(left)
