#### The idea
An LRU cache whose entries have weights. The recency order lives in a linked list (or an `OrderedDict`), the lookup in a hash map, and a running `used` total decides how many entries a `put` must evict. Each entry is inserted once and evicted at most once, so a long sequence of operations costs O(1) per operation on average, even though a single `put` can evict many entries.

#### A solution
```python
from collections import OrderedDict


class PrefixCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.entries = OrderedDict()          # key -> tokens, least recently used first

    def get(self, key):
        if key not in self.entries:
            return -1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key, tokens):
        if key in self.entries:               # replace, don't evict
            self.used -= self.entries.pop(key)
        if tokens > self.capacity:
            return []
        evicted = []
        while self.used + tokens > self.capacity:
            old, size = self.entries.popitem(last=False)
            self.used -= size
            evicted.append(old)
        self.entries[key] = tokens
        self.used += tokens
        return evicted
```

With your own linked list, `get` unlinks the node and relinks it after the head sentinel, and eviction pops the node before the tail sentinel.

#### What it costs
O(1) amortized per operation and O(number of entries) memory. Real prefix caches in vLLM and SGLang share prefixes between entries (a radix tree over tokens, evicting leaves first), and they count memory in KV blocks rather than tokens, but the eviction policy and its bookkeeping are the ones above.

#### Pitfalls
- Evicting before removing the old entry of the same key: the key can evict itself, or the cache evicts an innocent entry to make room for space it already owns.
- Storing an entry larger than the budget, which empties the whole cache for nothing.
- Treating `0` as a miss in `get`: a zero-token entry is a hit.
