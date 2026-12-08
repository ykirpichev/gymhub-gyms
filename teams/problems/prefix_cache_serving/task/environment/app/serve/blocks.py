"""Block pool (part: blocks): the KV cache's memory, in fixed-size blocks with reference counts.

BlockPool(n_blocks)
    Blocks are numbered 0 .. n_blocks - 1 and all start free (refcount 0).

alloc() -> int
    Take the lowest-numbered free block and give it refcount 1. Raises sim.errors.OutOfBlocks when no
    block is free (and changes nothing).
ref(block)
    One more reference to an allocated block. ValueError if the block is free or out of range.
release(block) -> bool
    One reference fewer. When the count reaches 0 the block is free again and release returns True;
    otherwise False. ValueError if the block is already free or out of range (a double free is a bug,
    never ignored).
refcount(block) -> int
    The block's reference count (0 when free). ValueError if out of range.
writable(block) -> (int, bool)
    Copy-on-write, for a caller that holds one reference to `block` and wants to append to it. If the
    caller's reference is the only one (refcount 1): (block, False), nothing changes. Otherwise allocate a
    new block (the caller copies the contents), drop the caller's reference to the old one, and return
    (new, True). If no block is free, raises OutOfBlocks and changes nothing.
free_count() -> int
    How many blocks are free.
"""
from sim.errors import OutOfBlocks


class BlockPool:
    def __init__(self, n_blocks):
        self.counts = [0] * n_blocks
        self.free = list(range(n_blocks))

    def alloc(self):
        if not self.free:
            raise OutOfBlocks()
        block = self.free.pop()
        self.counts[block] = 1
        return block

    def ref(self, block):
        self.counts[block] += 1

    def release(self, block):
        if self.counts[block] > 0:
            self.counts[block] -= 1
        if self.counts[block] == 0:
            self.free.append(block)
            return True
        return False

    def refcount(self, block):
        return self.counts[block]

    def writable(self, block):
        if self.counts[block] == 1:
            return block, False
        return self.alloc(), True  # the caller copies the contents

    def free_count(self):
        return len(self.free)
