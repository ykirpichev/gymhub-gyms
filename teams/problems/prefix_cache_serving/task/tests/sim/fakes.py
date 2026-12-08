"""A plain reference-counted pool for testing the prefix cache on its own (block ids never reused)."""


class FakePool:
    def __init__(self):
        self.counts = {}
        self.next = 0

    def alloc(self):
        block, self.next = self.next, self.next + 1
        self.counts[block] = 1
        return block

    def ref(self, block):
        if self.counts.get(block, 0) <= 0:
            raise ValueError(f"ref of free block {block}")
        self.counts[block] += 1

    def release(self, block):
        if self.counts.get(block, 0) <= 0:
            raise ValueError(f"release of free block {block}")
        self.counts[block] -= 1
        return self.counts[block] == 0

    def refcount(self, block):
        return self.counts.get(block, 0)
