"""Disjoint Set Union with path compression and union by size."""


class DisjointSet:
    """Maintain disjoint integer sets with near-constant amortized operations."""

    def __init__(self, size):
        if type(size) is not int or size < 0:
            raise ValueError("size must be a non-negative integer")
        self.parent = list(range(size))
        self.sizes = [1] * size
        self.components = size

    def find(self, element):
        """Return the representative of element, compressing its path."""
        if type(element) is not int or not 0 <= element < len(self.parent):
            raise IndexError("element must be an integer within the set range")
        if self.parent[element] != element:
            self.parent[element] = self.find(self.parent[element])
        return self.parent[element]

    def union(self, first, second):
        """Join two sets and return whether their components were distinct."""
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return False

        if self.sizes[first_root] < self.sizes[second_root]:
            first_root, second_root = second_root, first_root

        self.parent[second_root] = first_root
        self.sizes[first_root] += self.sizes[second_root]
        self.components -= 1
        return True

    def connected(self, first, second):
        """Return whether two elements currently belong to the same set."""
        return self.find(first) == self.find(second)


class RollbackDisjointSet:
    """Union by size without path compression; rollback to earlier stack snapshots."""

    def __init__(self,size):
        if type(size) is not int or size<0:
            raise ValueError("size must be a nonnegative integer")
        self._parents=list(range(size))
        self._sizes=[1]*size
        self._history=[]
        self.components=size

    def find(self,element):
        if type(element) is not int or not 0<=element<len(self._parents):
            raise IndexError(element)
        while element!=self._parents[element]:
            element=self._parents[element]
        return element

    def union(self,first,second):
        a,b=self.find(first),self.find(second)
        if a==b:
            return False
        if self._sizes[a]<self._sizes[b]:
            a,b=b,a
        self._history.append((a,b,self._sizes[a]))
        self._parents[b]=a
        self._sizes[a]+=self._sizes[b]
        self.components-=1
        return True

    def snapshot(self):
        return len(self._history)

    def rollback(self,snapshot):
        if type(snapshot) is not int or not 0<=snapshot<=len(self._history):
            raise ValueError("invalid snapshot")
        while len(self._history)>snapshot:
            a,b,old_size=self._history.pop()
            self._parents[b]=b
            self._sizes[a]=old_size
            self.components+=1

    def connected(self,first,second):
        return self.find(first)==self.find(second)
