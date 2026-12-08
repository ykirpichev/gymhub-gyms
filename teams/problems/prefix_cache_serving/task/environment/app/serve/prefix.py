"""Prefix cache (part: prefix): reuse the KV blocks of prompts that start the same way.

Only full blocks are cached. Block i of a token list is tokens[i*B:(i+1)*B]; its key is a hash chain, so a
block is found only after the very same tokens before it:

block_hash(parent, tokens) -> int
    64-bit FNV-1a over 8 bytes of `parent` (little-endian), then each token as 4 bytes (little-endian).
    FNV-1a: h = 0xcbf29ce484222325; for each byte: h = ((h ^ byte) * 0x100000001b3) mod 2**64.
    The first block's parent is 0.

PrefixCache(pool, block_size)
    `pool` has ref(block), release(block) and refcount(block) (a serve.blocks.BlockPool in the engine).
    The cache holds one reference to every block it caches.

match(tokens) -> list[int]
    The cached blocks for the longest run of full blocks at the start of `tokens`, stopping at the first
    miss, and never covering the whole list: at most (len(tokens) - 1) // B blocks, so at least one token is
    left for the model to compute. Takes one pool reference per returned block (for the caller) and marks
    each one used, in order.
peek(tokens) -> int
    How many blocks match(tokens) would return, without taking references or marking anything used.
insert(tokens, blocks)
    After a prefill: `blocks` is the sequence's block table and holds tokens. For each full block i (of
    len(tokens) // B), in order: if its key is not cached, cache blocks[i] under it and take a pool
    reference; either way, mark the key used.
evictable() -> int
    How many cached blocks only the cache holds (pool refcount 1).
evict(n) -> list[int]
    Free up to n cached blocks, one at a time: of the cached blocks that only the cache holds and that
    have no cached block after them in a chain (leaves), the least recently used. Drop it from the cache,
    release the cache's reference, and go on (its parent may now be a leaf). Returns the evicted blocks
    in order.
__len__() -> int
    How many blocks are cached.

"Used" is a clock: every mark gets the next tick, so a later mark is more recent.
"""
_MASK = (1 << 64) - 1


def block_hash(parent, tokens):
    h = 0xCBF29CE484222325
    for token in tokens:
        for byte in int(token).to_bytes(4, "little"):
            h = ((h ^ byte) * 0x100000001B3) & _MASK
    return h


class PrefixCache:
    def __init__(self, pool, block_size):
        self.pool = pool
        self.size = block_size
        self.entries = {}  # key -> {"block", "used"}
        self.clock = 0

    def _keys(self, tokens):
        parent = 0
        for i in range(len(tokens) // self.size):
            parent = block_hash(parent, tokens[i * self.size:(i + 1) * self.size])
            yield parent

    def peek(self, tokens):
        count = 0
        for key in self._keys(tokens):
            if key not in self.entries:
                break
            count += 1
        return count

    def match(self, tokens):
        out = []
        for key in self._keys(tokens):
            if key not in self.entries:
                break
            self.pool.ref(self.entries[key]["block"])
            out.append(self.entries[key]["block"])
        return out

    def insert(self, tokens, blocks):
        for i, key in enumerate(self._keys(tokens)):
            self.clock += 1
            self.entries.setdefault(key, {"block": blocks[i], "used": 0})["used"] = self.clock

    def evictable(self):
        return sum(1 for e in self.entries.values() if self.pool.refcount(e["block"]) == 1)

    def evict(self, n):
        out = []
        for key in sorted(self.entries, key=lambda k: self.entries[k]["used"])[:n]:
            entry = self.entries.pop(key)
            self.pool.release(entry["block"])
            out.append(entry["block"])
        return out

    def __len__(self):
        return len(self.entries)
