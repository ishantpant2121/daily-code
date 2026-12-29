"""Linear-time string matching and prefix-array algorithms."""


def prefix_function(text: str) -> list[int]:
    """Return the KMP prefix function at every string position."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    prefix = [0] * len(text)
    border = 0
    for index in range(1, len(text)):
        while border and text[index] != text[border]:
            border = prefix[border - 1]
        if text[index] == text[border]:
            border += 1
        prefix[index] = border
    return prefix


def kmp_search(text: str, pattern: str) -> list[int]:
    """Return every starting index of pattern in text in O(n + m) time."""
    if not isinstance(text, str) or not isinstance(pattern, str):
        raise TypeError("text and pattern must be strings")
    if pattern == "":
        return list(range(len(text) + 1))
    prefix = prefix_function(pattern)
    matches = []
    matched = 0
    for index, character in enumerate(text):
        while matched and character != pattern[matched]:
            matched = prefix[matched - 1]
        if character == pattern[matched]:
            matched += 1
        if matched == len(pattern):
            matches.append(index - len(pattern) + 1)
            matched = prefix[matched - 1]
    return matches


def z_function(text: str) -> list[int]:
    """Return Z values, where each value is a longest common prefix length."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return []
    z = [0] * len(text)
    z[0] = len(text)
    left = right = 0
    for index in range(1, len(text)):
        if index <= right:
            z[index] = min(right - index + 1, z[index - left])
        while index + z[index] < len(text) and text[z[index]] == text[index + z[index]]:
            z[index] += 1
        if index + z[index] - 1 > right:
            left, right = index, index + z[index] - 1
    return z


def rabin_karp_search(text: str, pattern: str) -> list[int]:
    """Return every pattern occurrence using a rolling polynomial hash.

    Candidate hash matches are verified against the original substring, so
    hash collisions never create false-positive positions. Empty patterns
    match every boundary, consistent with kmp_search().
    """
    if not isinstance(text, str) or not isinstance(pattern, str):
        raise TypeError("text and pattern must be strings")
    if pattern == "":
        return list(range(len(text) + 1))
    pattern_length = len(pattern)
    if pattern_length > len(text):
        return []

    base = 257
    modulus = 1_000_000_007
    highest_power = pow(base, pattern_length - 1, modulus)
    pattern_hash = 0
    window_hash = 0
    for index in range(pattern_length):
        pattern_hash = (pattern_hash * base + ord(pattern[index]) + 1) % modulus
        window_hash = (window_hash * base + ord(text[index]) + 1) % modulus

    matches = []
    last_start = len(text) - pattern_length
    for start in range(last_start + 1):
        if window_hash == pattern_hash and text[start:start + pattern_length] == pattern:
            matches.append(start)
        if start < last_start:
            outgoing = (ord(text[start]) + 1) * highest_power
            incoming = ord(text[start + pattern_length]) + 1
            window_hash = ((window_hash - outgoing) * base + incoming) % modulus
    return matches


def minimal_rotation_index(text: str) -> int:
    """Return the earliest starting index of a lexicographically minimal rotation.

    Uses two candidate starts and skips provably inferior prefixes in O(n) time.
    The empty string has rotation index zero.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    n = len(text)
    if not n:
        return 0
    doubled = text + text
    i, j, matched = 0, 1, 0
    while i < n and j < n and matched < n:
        a, b = doubled[i + matched], doubled[j + matched]
        if a == b:
            matched += 1
            continue
        if a > b:
            i += matched + 1
            if i <= j:
                i = j + 1
        else:
            j += matched + 1
            if j <= i:
                j = i + 1
        matched = 0
    return min(i, j)


def longest_palindromic_substring(text: str) -> str:
    """Return the longest contiguous palindrome, preferring the leftmost tie.

    Manacher's odd and even radius passes take O(n) time and O(n) space.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    n = len(text)
    best_start = best_length = 0
    for even in (False, True):
        radius = [0] * n
        left, right = 0, -1
        for center in range(n):
            if center > right:
                k = 0 if even else 1
            else:
                mirror = left + right - center + int(even)
                k = min(radius[mirror], right - center + 1)
            while (center - k - int(even) >= 0 and center + k < n
                   and text[center-k-int(even)] == text[center+k]):
                k += 1
            radius[center] = k
            start = center - k + (0 if even else 1)
            length = 2*k - (0 if even else 1)
            if length > best_length or (length == best_length and start < best_start):
                best_start, best_length = start, length
            if center + k - 1 > right:
                left, right = start, center + k - 1
    return text[best_start:best_start+best_length]


class AhoCorasick:
    """Compile nonempty string patterns and report overlapping matches."""

    def __init__(self, patterns):
        from collections import deque
        self._next = [{}]
        self._failure = [0]
        self._outputs = [[]]
        patterns = list(patterns)
        if any(not isinstance(p, str) or not p for p in patterns):
            raise ValueError("patterns must be nonempty strings")
        self._patterns = tuple(dict.fromkeys(patterns))
        for pattern in self._patterns:
            node = 0
            for char in pattern:
                if char not in self._next[node]:
                    self._next[node][char] = len(self._next)
                    self._next.append({})
                    self._failure.append(0)
                    self._outputs.append([])
                node = self._next[node][char]
            self._outputs[node].append(pattern)
        queue = deque(self._next[0].values())
        while queue:
            node = queue.popleft()
            for char, child in self._next[node].items():
                fallback = self._failure[node]
                while fallback and char not in self._next[fallback]:
                    fallback = self._failure[fallback]
                target = self._next[fallback].get(char, 0)
                self._failure[child] = target
                self._outputs[child].extend(self._outputs[target])
                queue.append(child)

    def search(self, text: str) -> dict[str, list[int]]:
        """Return positions per unique pattern, including zero-match patterns."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        result = {pattern: [] for pattern in self._patterns}
        node = 0
        for index, char in enumerate(text):
            while node and char not in self._next[node]:
                node = self._failure[node]
            node = self._next[node].get(char, 0)
            for pattern in self._outputs[node]:
                result[pattern].append(index - len(pattern) + 1)
        return result


def longest_common_substring(first,second):
    """Return a longest common contiguous substring; earliest first-string tie wins."""
    if not isinstance(first,str) or not isinstance(second,str):
        raise TypeError("both inputs must be strings")
    previous=[0]*(len(second)+1)
    best_length=best_start=0
    for i,a in enumerate(first,1):
        current=[0]*(len(second)+1)
        for j,b in enumerate(second,1):
            if a==b:
                length=previous[j-1]+1
                current[j]=length
                start=i-length
                if length>best_length or (length==best_length and start<best_start):
                    best_length,best_start=length,start
        previous=current
    return first[best_start:best_start+best_length]


def minimum_covering_substring(text, required):
    """Return shortest substring containing required character multiplicities; ties prefer earliest."""
    from collections import Counter
    need = Counter(required)
    if not need:
        return ""
    missing = sum(need.values())
    left = 0
    best = None
    for right,char in enumerate(text):
        if need[char] > 0:
            missing -= 1
        need[char] -= 1
        while not missing:
            if best is None or right-left+1 < best[1]-best[0]:
                best = (left,right+1)
            first = text[left]
            need[first] += 1
            if need[first] > 0:
                missing += 1
            left += 1
    return "" if best is None else text[best[0]:best[1]]
