"""KV-cache block allocator (part: kv_cache)."""


class OutOfBlocks(Exception):
    pass


class BlockAllocator:
    """Fixed pool of `num_blocks` blocks of `block_size` tokens each.

    Contract:
      blocks_for(tokens)        blocks needed to hold `tokens` tokens (a partly used block counts)
      free_blocks               blocks not held by any request
      allocate(req_id, tokens)  hold enough blocks for `tokens`; OutOfBlocks (and nothing held) if short
      grow(req_id, tokens)      the request now has `tokens` tokens in total: hold more blocks if needed;
                                OutOfBlocks (and nothing changed) if short
      release(req_id)           give back every block the request holds; unknown ids are ignored
    """

    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = num_blocks
        self._held = {}  # req_id -> blocks
        self._initial = {}

    def blocks_for(self, tokens):
        return tokens // self.block_size

    def allocate(self, req_id, tokens):
        need = self.blocks_for(tokens)
        if need > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= need
        self._held[req_id] = need
        self._initial[req_id] = need

    def grow(self, req_id, tokens):
        extra = self.blocks_for(tokens) - self._held[req_id]
        if extra <= 0:
            return
        if extra > self.free_blocks:
            raise OutOfBlocks(req_id)
        self.free_blocks -= extra
        self._held[req_id] += extra

    def release(self, req_id):
        if req_id not in self._held:
            return
        self.free_blocks += self._initial.pop(req_id)
        del self._held[req_id]
