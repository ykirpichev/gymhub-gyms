# Prompt prefix cache with a token budget

**Level:** medium   **Teaches:** class design, hash map plus doubly linked list, eviction with sized entries

## Task

An LLM server caches the KV state of common prompt prefixes (system prompts, few-shot examples) so they don't have to be recomputed. Memory is measured in tokens. Write a class `PrefixCache` with a budget of `capacity` tokens that evicts the **least recently used** prefixes when it runs out of room.

This exercise has no `solve`. The tests build `PrefixCache(capacity)`, replay `ops` against it in order, and compare what every call returns.

## Arguments

| Name       | Type         | Role                                                          |
| ---------- | ------------ | ------------------------------------------------------------- |
| `capacity` | `int`        | the token budget, `>= 1`                                      |
| `ops`      | `list[list]` | `["get", key]` or `["put", key, tokens]`, applied in order     |
| returns    | `list`       | the return value of every call, in order (built by the tests) |

Your class:

| Method                   | Behavior |
| ------------------------ | -------- |
| `__init__(capacity)`     | an empty cache |
| `get(key)`               | the stored token count for `key`, or `-1` if absent; a hit makes `key` the most recently used |
| `put(key, tokens)`       | store `key` with size `tokens` (`>= 0`) as the most recently used entry, evicting least recently used entries until the total fits in `capacity`; returns the list of evicted keys, oldest first |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
class PrefixCache {
  public:
    PrefixCache(int capacity);
    int get(const string& key);                         // tokens, or -1
    vector<string> put(const string& key, int tokens);  // evicted keys, oldest first
};
```

In Rust:

```rust
pub struct PrefixCache { /* your fields */ }

impl PrefixCache {
    pub fn new(capacity: i64) -> Self;
    pub fn get(&mut self, key: &str) -> i64;                   // tokens, or -1
    pub fn put(&mut self, key: &str, tokens: i64) -> Vec<String>; // evicted keys, oldest first
}
```

## Rules

- Putting an existing key replaces its old size first. The entry is never evicted to make room for itself.
- An entry larger than the whole budget (`tokens > capacity`) is never stored: `put` removes any old entry for that key and returns `[]`.
- Removing an old entry for the same key does not count as an eviction.

## Example

```
capacity = 10
put("sys", 4) -> []          cache: sys(4)                     used 4
put("faq", 3) -> []          cache: sys(4) faq(3)              used 7   (oldest first)
get("sys")    -> 4           cache: faq(3) sys(4)
put("doc", 5) -> ["faq"]     7 + 5 > 10: evict faq             used 9
get("faq")    -> -1
put("huge", 11) -> []        larger than the budget: not stored
put("sys", 9) -> ["doc"]     sys's old 4 is replaced; 5 + 9 > 10: evict doc
get("doc")    -> -1
results = [[], [], 4, ["faq"], -1, [], ["doc"], -1]
```

## How to think about it

A dictionary finds an entry in O(1) but doesn't know which is oldest. A doubly linked list ordered by recency moves an entry to the front and drops one from the back in O(1). Put the two together: the dict maps keys to list nodes. The new part compared with a classic LRU cache is that one `put` may evict **several** entries, and you track the running total of tokens instead of a count.

## Tests

No ops, gets on an empty cache, an exactly full cache, one put evicting several entries, an entry larger than the budget, resizing an entry in place, recency refreshed by `get`, a zero-token entry, and random op streams. Benchmark input: a budget of 500,000 tokens and 300,000 random ops. `bench` fails if the median is over **600 ms** in Python; keeping the order in a plain list (O(n) per operation) takes far longer.
