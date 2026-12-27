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


class RangeAddSumTree:
    """Integer range increments and half-open sums in O(log n) per operation."""

    def __init__(self, values):
        items = list(values)
        if any(type(value) is not int for value in items):
            raise ValueError("values must be integers")
        self.n = len(items)
        size = 1 << max(0, (self.n - 1).bit_length())
        self._size = size
        self._sum = [0] * (2 * size)
        self._lazy = [0] * (2 * size)
        self._sum[size:size+self.n] = items
        for node in range(size - 1, 0, -1):
            self._sum[node] = self._sum[2*node] + self._sum[2*node+1]

    def _validate(self, left, right):
        if type(left) is not int or type(right) is not int or not 0 <= left <= right <= self.n:
            raise IndexError((left, right))

    def _apply(self, node, width, delta):
        self._sum[node] += width * delta
        self._lazy[node] += delta

    def _push(self, node, width):
        if self._lazy[node] and width > 1:
            self._apply(node*2, width//2, self._lazy[node])
            self._apply(node*2+1, width//2, self._lazy[node])
            self._lazy[node] = 0

    def add(self, left, right, delta):
        self._validate(left, right)
        if type(delta) is not int:
            raise ValueError("delta must be an integer")
        def visit(node, lo, hi):
            if right <= lo or hi <= left:
                return
            if left <= lo and hi <= right:
                self._apply(node, hi-lo, delta)
                return
            self._push(node, hi-lo)
            mid = (lo+hi)//2
            visit(node*2, lo, mid)
            visit(node*2+1, mid, hi)
            self._sum[node] = self._sum[node*2] + self._sum[node*2+1]
        if left != right:
            visit(1, 0, self._size)

    def query(self, left, right):
        self._validate(left, right)
        def visit(node, lo, hi):
            if right <= lo or hi <= left:
                return 0
            if left <= lo and hi <= right:
                return self._sum[node]
            self._push(node, hi-lo)
            mid = (lo+hi)//2
            return visit(node*2, lo, mid) + visit(node*2+1, mid, hi)
        return visit(1, 0, self._size) if left != right else 0
