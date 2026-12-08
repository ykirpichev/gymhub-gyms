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

<details><summary>The same in C++</summary>

```cpp
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// A list of (key, tokens), most recent first, plus a hash map from key to its list node.
// put evicts from the back until the new entry fits the token budget.
class PrefixCache {
  public:
    PrefixCache(int capacity) : capacity(capacity) {}

    int get(const string& key) {
        auto it = where.find(key);
        if (it == where.end()) return -1;
        order.splice(order.begin(), order, it->second);
        return it->second->second;
    }

    vector<string> put(const string& key, int tokens) {
        auto it = where.find(key);
        if (it != where.end()) {
            used -= it->second->second;
            order.erase(it->second);
            where.erase(it);
        }
        vector<string> evicted;
        if (tokens > capacity) return evicted;
        while (used + tokens > capacity) {
            auto& [old, size] = order.back();
            used -= size;
            evicted.push_back(old);
            where.erase(old);
            order.pop_back();
        }
        order.emplace_front(key, tokens);
        where[key] = order.begin();
        used += tokens;
        return evicted;
    }

  private:
    long long capacity, used = 0;
    list<pair<string, int>> order;
    unordered_map<string, list<pair<string, int>>::iterator> where;
};
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::{BTreeMap, HashMap};

// Recency as a counter: every use gets a new stamp. `order` maps stamp -> key, so its first
// entry is the least recently used; `entries` maps key -> (stamp, tokens). O(log n) per call.
pub struct PrefixCache {
    capacity: i64,
    used: i64,
    clock: u64,
    order: BTreeMap<u64, String>,
    entries: HashMap<String, (u64, i64)>,
}

impl PrefixCache {
    pub fn new(capacity: i64) -> Self {
        PrefixCache { capacity, used: 0, clock: 0, order: BTreeMap::new(), entries: HashMap::new() }
    }

    pub fn get(&mut self, key: &str) -> i64 {
        let clock = self.clock + 1;
        match self.entries.get_mut(key) {
            Some(entry) => {
                let key = self.order.remove(&entry.0).unwrap();
                entry.0 = clock;
                self.order.insert(clock, key);
                self.clock = clock;
                entry.1
            }
            None => -1,
        }
    }

    pub fn put(&mut self, key: &str, tokens: i64) -> Vec<String> {
        if let Some((stamp, size)) = self.entries.remove(key) {
            self.order.remove(&stamp);
            self.used -= size;
        }
        let mut evicted = Vec::new();
        if tokens > self.capacity {
            return evicted;
        }
        while self.used + tokens > self.capacity {
            let (&stamp, _) = self.order.iter().next().unwrap();
            let old = self.order.remove(&stamp).unwrap();
            self.used -= self.entries.remove(&old).unwrap().1;
            evicted.push(old);
        }
        self.clock += 1;
        self.order.insert(self.clock, key.to_string());
        self.entries.insert(key.to_string(), (self.clock, tokens));
        self.used += tokens;
        evicted
    }
}
```

</details>

With your own linked list, `get` unlinks the node and relinks it after the head sentinel, and eviction pops the node before the tail sentinel.

#### What it costs
O(1) amortized per operation and O(number of entries) memory. Real prefix caches in vLLM and SGLang share prefixes between entries (a radix tree over tokens, evicting leaves first), and they count memory in KV blocks rather than tokens, but the eviction policy and its bookkeeping are the ones above.

#### Pitfalls
- Evicting before removing the old entry of the same key: the key can evict itself, or the cache evicts an innocent entry to make room for space it already owns.
- Storing an entry larger than the budget, which empties the whole cache for nothing.
- Treating `0` as a miss in `get`: a zero-token entry is a hit.
