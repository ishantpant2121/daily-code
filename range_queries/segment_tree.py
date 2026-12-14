class RangeSumTree:
    """Iterative segment tree with point assignment and half-open queries."""
    def __init__(self, values):
        values = list(values)
        self.n = len(values)
        self.tree = [0] * self.n + values
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]

    def set(self, index, value):
        if not 0 <= index < self.n:
            raise IndexError(index)
        i = index + self.n
        self.tree[i] = value
        while i > 1:
            i //= 2
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]

    def query(self, left, right):
        if not 0 <= left <= right <= self.n:
            raise IndexError((left, right))
        left += self.n
        right += self.n
        total = 0
        while left < right:
            if left & 1:
                total += self.tree[left]
                left += 1
            if right & 1:
                right -= 1
                total += self.tree[right]
            left //= 2
            right //= 2
        return total
