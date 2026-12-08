#!/bin/bash
# Wrong: every part right except the scheduler, which admits smaller requests behind one that does not fit.
set -e
cat > /app/serve/blocks.py <<'PY'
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

    def _check(self, block):
        if not isinstance(block, int) or not 0 <= block < len(self.counts):
            raise ValueError(f"no block {block!r}")

    def alloc(self):
        for block, count in enumerate(self.counts):
            if count == 0:
                self.counts[block] = 1
                return block
        raise OutOfBlocks()

    def ref(self, block):
        self._check(block)
        if self.counts[block] == 0:
            raise ValueError(f"block {block} is free")
        self.counts[block] += 1

    def release(self, block):
        self._check(block)
        if self.counts[block] == 0:
            raise ValueError(f"block {block} is already free")
        self.counts[block] -= 1
        return self.counts[block] == 0

    def refcount(self, block):
        self._check(block)
        return self.counts[block]

    def writable(self, block):
        self._check(block)
        if self.counts[block] == 0:
            raise ValueError(f"block {block} is free")
        if self.counts[block] == 1:
            return block, False
        new = self.alloc()
        self.release(block)
        return new, True

    def free_count(self):
        return self.counts.count(0)
PY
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
cat > /app/serve/spec.py <<'PY'
"""Speculative decoding (part: spec): accept or reject the draft model's tokens so that the output is
distributed exactly as if the target model had sampled every token itself.

Weights are lists of non-negative ints over the vocabulary (not normalised): p = target, q = draft,
P = sum(p), Q = sum(q); the probability of token x is p[x] / P. A uniform u is a pair (num, den) meaning
num / den, with 0 <= num < den.

sample(weights, u) -> int
    Inverse CDF: the smallest token y with (weights[0] + ... + weights[y]) * den > num * sum(weights).

verify(draft, q_rows, p_rows, uniforms) -> list[int]
    draft: the k tokens the draft model proposed (k >= 0); q_rows[i]: the draft weights draft[i] was
    sampled from; p_rows: k + 1 rows of target weights, p_rows[i] for position i (p_rows[k] is the
    position after the last draft token); uniforms: k + 1 uniforms.
    For i = 0 .. k-1, with x = draft[i], p = p_rows[i], q = q_rows[i]: accept x when
        uniforms[i] < (p[x] / P) / (q[x] / Q)       i.e.  num * q[x] * P < den * p[x] * Q
    (a token the draft gave weight 0 is rejected). At the first rejection, at position i, sample the
    replacement from the residual r[y] = max(0, p[y] * Q - q[y] * P) with uniforms[k]; if every r[y] is 0,
    sample from p_rows[i] instead. Return draft[:i] + [replacement].
    If all k are accepted, sample one bonus token from p_rows[k] with uniforms[k] and return draft + [bonus].
    Exact integer arithmetic only: no floats.
"""


def sample(weights, u):
    num, den = u
    total = sum(weights)
    acc = 0
    for token, w in enumerate(weights):
        acc += w
        if acc * den > num * total:
            return token
    raise ValueError("u must be below 1 and the weights not all 0")


def verify(draft, q_rows, p_rows, uniforms):
    k = len(draft)
    for i, x in enumerate(draft):
        p, q = p_rows[i], q_rows[i]
        P, Q = sum(p), sum(q)
        num, den = uniforms[i]
        if q[x] > 0 and num * q[x] * P < den * p[x] * Q:
            continue
        residual = [max(0, p[y] * Q - q[y] * P) for y in range(len(p))]
        return list(draft[:i]) + [sample(residual if any(residual) else p, uniforms[k])]
    return list(draft) + [sample(p_rows[k], uniforms[k])]
PY
cat > /app/serve/stream.py <<'PY'
"""Streaming detokenizer (part: stream): turn token bytes into text as they arrive, and stop at a stop
string, without ever taking back text already sent.

Decoder(stops)
    stops: list of non-empty strings.

push(data: bytes) -> str
    Add one token's bytes and return the text that is now certain, which is:
      1. Decode incrementally as UTF-8 with errors="replace": a character whose bytes have not all arrived
         yet is held back; bytes that can never form a valid character become U+FFFD exactly as
         bytes.decode("utf-8", "replace") would.
      2. Of the decoded text not sent yet, if a stop string occurs in it, send the text before the earliest
         occurrence, mark the decoder stopped, and drop the rest.
      3. Otherwise hold back the longest end of it that is the start of some stop string (shorter than that
         stop string), and send the rest.
    After the decoder has stopped, push returns "" and changes nothing.
flush() -> str
    The end of the stream: decode whatever bytes are held as final (U+FFFD for an incomplete character, as
    bytes.decode would) and return all text not sent yet, cut at a stop string if one occurs (then the
    decoder is stopped). After a stop, "".
stopped -> bool
    Whether a stop string has been seen.

So the concatenation of everything sent equals the whole byte stream decoded with errors="replace",
cut before the earliest stop string.
"""
import codecs


class Decoder:
    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.stopped = False

    def _emit(self, final):
        text = self.pending
        hits = [i for i in (text.find(s) for s in self.stops) if i >= 0]
        if hits:
            self.stopped = True
            self.pending = ""
            return text[:min(hits)]
        hold = 0 if final else max([k for s in self.stops for k in range(1, len(s)) if text.endswith(s[:k])], default=0)
        self.pending = text[len(text) - hold:] if hold else ""
        return text[:len(text) - hold]

    def push(self, data):
        if self.stopped:
            return ""
        self.pending += self.decoder.decode(bytes(data))
        return self._emit(final=False)

    def flush(self):
        if self.stopped:
            return ""
        self.pending += self.decoder.decode(b"", final=True)
        return self._emit(final=True)
PY
cat > /app/serve/scheduler.py <<'PY'
"""Scheduler (part: scheduler): who runs this step when the KV cache is full. POLICY.md is the contract.

plan(running, waiting, free_blocks, step, config) -> {"preempt": [ids], "admit": [ids]}
    running: [{"id", "tier", "arrival", "admitted_at", "need", "held"}]
    waiting: [{"id", "tier", "arrival", "need"}]
    config:  {"max_running", "starve_after", "rescue_after"}
    A pure function: it does not change its arguments.
"""


def _victim_order(requests):
    return sorted(requests, key=lambda r: (r["tier"] == "batch", r["admitted_at"], r["id"]), reverse=True)


def plan(running, waiting, free_blocks, step, config):
    preempt, admit = [], []
    kept = list(running)
    spare = free_blocks - sum(r["need"] for r in kept)
    for victim in _victim_order(running):
        if spare >= 0:
            break
        kept.remove(victim)
        preempt.append(victim["id"])
        spare += victim["held"] + victim["need"]

    def promoted(r):
        return r["tier"] == "batch" and step - r["arrival"] >= config["starve_after"]

    front = sorted((r for r in waiting if r["tier"] != "batch" or promoted(r)), key=lambda r: (r["arrival"], r["id"]))
    back = sorted((r for r in waiting if r["tier"] == "batch" and not promoted(r)), key=lambda r: (r["arrival"], r["id"]))
    stopped = None
    for r in front + back:
        if r["need"] <= spare and len(kept) + len(admit) < config["max_running"]:
            admit.append(r["id"])
            spare -= r["need"]
        elif stopped is None:
            stopped = r  # a smaller request behind it may still fit
    if stopped is not None and stopped["tier"] == "interactive" and step - stopped["arrival"] >= config["rescue_after"]:
        batch = [r for r in _victim_order(kept) if r["tier"] == "batch"]
        slots = config["max_running"] - len(kept) - len(admit)

        def fits(sp, sl):
            return stopped["need"] <= sp and sl >= 1

        if fits(spare + sum(r["held"] + r["need"] for r in batch), slots + len(batch)):
            for victim in batch:
                if fits(spare, slots):
                    break
                preempt.append(victim["id"])
                spare += victim["held"] + victim["need"]
                slots += 1
            admit.append(stopped["id"])
    return {"preempt": preempt, "admit": admit}
PY
