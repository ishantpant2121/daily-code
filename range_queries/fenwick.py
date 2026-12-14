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
