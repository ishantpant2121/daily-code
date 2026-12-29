"""Space-efficient dynamic programming exercises."""


def climbing_stairs(n):
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative integer")
    # Fast doubling computes F(n + 1) in logarithmically many steps.
    a, b = 0, 1
    for bit in bin(n + 1)[2:]:
        c = a * (2 * b - a)
        d = a * a + b * b
        a, b = (c, d) if bit == "0" else (d, c + d)
    return a


def coin_change(coins, amount):
    """Return the minimum number of coins needed to make amount.

    Coins may be supplied as any iterable, including a one-shot generator.
    Returns -1 when the amount cannot be formed.
    """
    if type(amount) is not int or amount < 0:
        raise ValueError("amount must be a non-negative integer")
    coins = list(coins)
    if any(type(coin) is not int or coin <= 0 for coin in coins):
        raise ValueError("coins must be positive integers")
    coins = sorted({coin for coin in coins if coin <= amount})
    if amount == 0:
        return 0
    if not coins:
        return -1
    from math import gcd
    divisor = gcd(*coins)
    if amount % divisor:
        return -1
    amount //= divisor
    coins = [coin // divisor for coin in coins]
    dp = [0] + [amount + 1] * amount
    for total in range(1, amount + 1):
        for coin in coins:
            if coin > total:
                break
            dp[total] = min(dp[total], dp[total - coin] + 1)
    return dp[amount] if dp[amount] <= amount else -1


def longest_increasing_subsequence(values):
    from bisect import bisect_left
    tails = []
    for value in values:
        index = bisect_left(tails, value)
        if index == len(tails):
            tails.append(value)
        else:
            tails[index] = value
    return len(tails)


def knapsack_01(values, weights, capacity):
    """Return the maximum value for 0/1 knapsack using O(capacity) space."""
    if len(values) != len(weights):
        raise ValueError("values and weights must have equal lengths")
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a non-negative integer")
    if any(type(weight) is not int or weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative integers")
    # No feasible selection can use more than the sum of eligible weights.
    capacity = min(capacity, sum(weight for weight in weights if weight <= capacity))
    best = [0] * (capacity + 1)
    for value, weight in zip(values, weights):
        for remaining in range(capacity, weight - 1, -1):
            best[remaining] = max(
                best[remaining],
                best[remaining - weight] + value,
            )
    return best[capacity]


def longest_common_subsequence_length(first, second):
    """Return the LCS length in O(m*n) time and O(min(m, n)) space."""
    if len(first) < len(second):
        first, second = second, first
    previous = [0] * (len(second) + 1)
    for left in first:
        current = [0]
        for index, right in enumerate(second, start=1):
            if left == right:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def longest_common_subsequence(first, second):
    """Return one longest common subsequence as a list of elements.

    Uses a full O(m*n) dynamic-programming table to reconstruct an actual
    subsequence. On equal-length alternatives, backtracking moves upward,
    making the result deterministic for a given pair of inputs.
    """
    left_values = list(first)
    right_values = list(second)
    rows = len(left_values)
    columns = len(right_values)
    table = [[0] * (columns + 1) for _ in range(rows + 1)]

    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            if left_values[row - 1] == right_values[column - 1]:
                table[row][column] = table[row - 1][column - 1] + 1
            else:
                table[row][column] = max(
                    table[row - 1][column],
                    table[row][column - 1],
                )

    result = []
    row, column = rows, columns
    while row and column:
        if left_values[row - 1] == right_values[column - 1]:
            result.append(left_values[row - 1])
            row -= 1
            column -= 1
        elif table[row - 1][column] >= table[row][column - 1]:
            row -= 1
        else:
            column -= 1
    result.reverse()
    return result


def edit_distance(source, target):
    """Return Levenshtein distance using O(m*n) time and O(min(m, n)) space."""
    if len(source) < len(target):
        source, target = target, source
    previous = list(range(len(target) + 1))
    for row, left in enumerate(source, start=1):
        current = [row]
        for column, right in enumerate(target, start=1):
            substitution = 0 if left == right else 1
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + substitution,
            ))
        previous = current
    return previous[-1]


def reconstruct_lis(values):
    """Return one longest strictly increasing subsequence in O(n log n) time."""
    from bisect import bisect_left
    items = list(values)
    tails = []
    tail_indices = []
    previous = [-1] * len(items)
    for index, value in enumerate(items):
        position = bisect_left(tails, value)
        if position:
            previous[index] = tail_indices[position - 1]
        if position == len(tails):
            tails.append(value)
            tail_indices.append(index)
        else:
            tails[position] = value
            tail_indices[position] = index
    result = []
    current = tail_indices[-1] if tail_indices else -1
    while current != -1:
        result.append(items[current])
        current = previous[current]
    return result[::-1]


def coin_change_combinations(coins, amount):
    """Count unordered multisets of unlimited coins that sum to amount.

    Runs in pseudo-polynomial O(amount * unique denominations) time.
    """
    if type(amount) is not int or amount < 0:
        raise ValueError("amount must be a non-negative integer")
    denominations = list(coins)
    if any(type(coin) is not int or coin <= 0 for coin in denominations):
        raise ValueError("coins must be positive integers")
    denominations = sorted({coin for coin in denominations if coin <= amount})
    if amount == 0:
        return 1
    if not denominations:
        return 0
    from math import gcd
    divisor = gcd(*denominations)
    if amount % divisor:
        return 0
    amount //= divisor
    ways = [1] + [0] * amount
    for coin in denominations:
        coin //= divisor
        for total in range(coin, amount + 1):
            ways[total] += ways[total - coin]
    return ways[amount]


def minimum_partition_difference(values):
    """Minimum difference between sums of two partitions of nonnegative integers.

    Uses a bitset of half the sum (pseudo-polynomial space and time).
    """
    items = list(values)
    if any(type(value) is not int or value < 0 for value in items):
        raise ValueError("values must be non-negative integers")
    total = sum(items)
    target = total // 2
    reachable = 1
    mask = (1 << (target + 1)) - 1
    for value in items:
        if value <= target:
            reachable |= (reachable << value) & mask
        if reachable >> target & 1:
            return total - 2 * target
    return total - 2 * (reachable.bit_length() - 1)


def weighted_interval_schedule(jobs):
    """Return (maximum reward, selected jobs) for (start, end, integer reward).

    Nonoverlapping intervals may touch. Negative-reward jobs may be skipped.
    """
    from bisect import bisect_right
    items = list(jobs)
    for start, end, reward in items:
        if start >= end or type(reward) is not int:
            raise ValueError("job must have start < end and an integer reward")
    items.sort(key=lambda item: (item[1], item[0]))
    ends = [item[1] for item in items]
    best = [0] * (len(items) + 1)
    previous = []
    chosen = []
    for i, (start, end, reward) in enumerate(items):
        predecessor = bisect_right(ends, start, hi=i)
        previous.append(predecessor)
        take = best[predecessor] + reward
        chosen.append(take > best[i])
        best[i + 1] = max(best[i], take)
    selected = []
    i = len(items)
    while i:
        if chosen[i - 1]:
            selected.append(items[i - 1])
            i = previous[i - 1]
        else:
            i -= 1
    return best[-1], selected[::-1]


def longest_palindromic_subsequence_length(sequence):
    """Return the longest palindromic subsequence length in O(n²) time, O(n) space."""
    items = list(sequence)
    best = [0] * len(items)
    for left in range(len(items) - 1, -1, -1):
        diagonal = 0
        best[left] = 1
        for right in range(left + 1, len(items)):
            old = best[right]
            if items[left] == items[right]:
                best[right] = diagonal + 2
            else:
                best[right] = max(best[right], best[right - 1])
            diagonal = old
    return best[-1] if best else 0


def matrix_chain_order(dimensions):
    """Return (minimum scalar multiplications, parenthesized expression).

    dimensions encodes matrices A1..An of shape dimensions[i] x dimensions[i+1].
    Uses O(n³) time and O(n²) table space, with iterative reconstruction.
    """
    dims = list(dimensions)
    if len(dims) < 2 or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("at least two positive integer dimensions required")
    n = len(dims) - 1
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for width in range(2, n + 1):
        for i in range(n - width + 1):
            j = i + width - 1
            best = None
            for k in range(i, j):
                candidate = cost[i][k] + cost[k+1][j] + dims[i]*dims[k+1]*dims[j+1]
                if best is None or candidate < best:
                    best = candidate
                    split[i][j] = k
            cost[i][j] = best
    tokens = []
    stack = [(0, n-1)]
    while stack:
        part = stack.pop()
        if isinstance(part, str):
            tokens.append(part)
        else:
            i, j = part
            if i == j:
                tokens.append(f"A{i+1}")
            else:
                k = split[i][j]
                stack.extend([")", (k+1,j), " × ", (i,k), "("])
    return cost[0][n-1], "".join(tokens)


def maximum_subarray_product(values):
    """Return the maximum nonempty contiguous product using constant extra space."""
    iterator = iter(values)
    try:
        value = next(iterator)
    except StopIteration:
        raise ValueError("values must not be empty") from None
    if type(value) is not int:
        raise ValueError("values must be integers")
    low = high = best = value
    for value in iterator:
        if type(value) is not int:
            raise ValueError("values must be integers")
        low,high = min(value,low*value,high*value),max(value,low*value,high*value)
        best = max(best,high)
    return best


def grid_path_count(blocked):
    """Count top-left to bottom-right paths moving only down and right."""
    rows = iter(blocked)
    first = next(rows,None)
    if first is None:
        return 0
    from itertools import chain
    first = list(first)
    width = len(first)
    ways = [0]*width
    if width:
        ways[0] = 1
    for row in chain([first],rows):
        row = list(row)
        if len(row) != width or any(type(cell) is not bool for cell in row):
            raise ValueError("grid must have equal-width boolean rows")
        for col, obstacle in enumerate(row):
            if obstacle:
                ways[col] = 0
            elif col:
                ways[col] += ways[col-1]
    return ways[-1] if width else 0
