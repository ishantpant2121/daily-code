"""A character trie with iterative, bounded prefix completion."""
class Trie:
    def __init__(self):
        self._root = [{},False]

    def insert(self, word):
        node = self._root
        for char in word:
            node = node[0].setdefault(char,[{},False])
        node[1] = True

    def _find(self, prefix):
        node = self._root
        for char in prefix:
            node = node[0].get(char)
            if node is None:
                return None
        return node

    def contains(self, word):
        node = self._find(word)
        return node is not None and node[1]

    def complete(self, prefix, *, limit=10):
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be nonnegative")
        node = self._find(prefix)
        if node is None:
            return []
        result, stack = [], [(prefix,node)]
        while stack and len(result) < limit:
            word, current = stack.pop()
            if current[1]:
                result.append(word)
            for char in sorted(current[0],reverse=True):
                stack.append((word+char,current[0][char]))
        return result
