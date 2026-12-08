#!/bin/bash
# Part "prefix": chained FNV-1a keys, never match the whole prompt, references held, LRU eviction of cache-only leaves.
set -e
cat > /app/serve/prefix.py <<'PY'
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
    data = int(parent).to_bytes(8, "little") + b"".join(int(t).to_bytes(4, "little") for t in tokens)
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & _MASK
    return h


class PrefixCache:
    def __init__(self, pool, block_size):
        self.pool = pool
        self.size = block_size
        self.entries = {}  # key -> {"block", "parent", "children", "used"}
        self.clock = 0

    def _keys(self, tokens, limit):
        parent = 0
        for i in range(limit):
            parent = block_hash(parent, tokens[i * self.size:(i + 1) * self.size])
            yield parent

    def _touch(self, key):
        self.clock += 1
        self.entries[key]["used"] = self.clock

    def peek(self, tokens):
        count = 0
        for key in self._keys(tokens, (len(tokens) - 1) // self.size if tokens else 0):
            if key not in self.entries:
                break
            count += 1
        return count

    def match(self, tokens):
        out = []
        for key in self._keys(tokens, (len(tokens) - 1) // self.size if tokens else 0):
            entry = self.entries.get(key)
            if entry is None:
                break
            self.pool.ref(entry["block"])
            self._touch(key)
            out.append(entry["block"])
        return out

    def insert(self, tokens, blocks):
        parent = 0
        for i, key in enumerate(self._keys(tokens, len(tokens) // self.size)):
            if key not in self.entries:
                self.pool.ref(blocks[i])
                self.entries[key] = {"block": blocks[i], "parent": parent, "children": 0, "used": 0}
                if parent:
                    self.entries[parent]["children"] += 1
            self._touch(key)
            parent = key

    def evictable(self):
        return sum(1 for e in self.entries.values() if self.pool.refcount(e["block"]) == 1)

    def evict(self, n):
        out = []
        while len(out) < n:
            leaves = [(e["used"], key) for key, e in self.entries.items()
                      if e["children"] == 0 and self.pool.refcount(e["block"]) == 1]
            if not leaves:
                break
            _used, key = min(leaves)
            entry = self.entries.pop(key)
            if entry["parent"] in self.entries:
                self.entries[entry["parent"]]["children"] -= 1
            self.pool.release(entry["block"])
            out.append(entry["block"])
        return out

    def __len__(self):
        return len(self.entries)
PY
