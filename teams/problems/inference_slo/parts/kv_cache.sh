#!/bin/bash
# Part "kv_cache": a partly used block is a block (ceil), and release gives back grown blocks too.
set -e
cat > /app/serve/kv_cache.py <<'PY'
"""KV-cache block allocator (part: kv_cache)."""


class OutOfBlocks(Exception):
    pass


class BlockAllocator:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = num_blocks
        self._held = {}  # req_id -> blocks

    def blocks_for(self, tokens):
        return -(-tokens // self.block_size)

    def allocate(self, req_id, tokens):
        need = self.blocks_for(tokens)
        if need > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= need
        self._held[req_id] = self._held.get(req_id, 0) + need

    def grow(self, req_id, tokens):
        extra = self.blocks_for(tokens) - self._held.get(req_id, 0)
        if extra <= 0:
            return
        if extra > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= extra
        self._held[req_id] = self._held.get(req_id, 0) + extra

    def release(self, req_id):
        self.free_blocks += self._held.pop(req_id, 0)
PY
