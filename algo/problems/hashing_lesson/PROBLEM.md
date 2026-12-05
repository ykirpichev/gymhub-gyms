# Lesson: hash maps, caches and tries

A hash map is the default index of practical code: `O(1)` expected insert, lookup and delete by key. Most "design a
structure" questions combine a hash map with **one other structure** that keeps the order the map cannot: a linked
list for recency, a heap for priority, a trie for prefixes.

## Hash maps, briefly

A hash function scatters keys over buckets; collisions are resolved by chaining or probing, and the table doubles
when it gets full, which keeps operations `O(1)` **amortized**. Two practical cautions: keys must be immutable and
hash consistently (tuples, not lists), and iteration order is insertion order in Python but carries no other meaning.

## The LRU cache: map + doubly linked list

To evict the least recently used entry in `O(1)`, keep entries in a doubly linked list ordered by recency, and a map
from key to list node. A hit moves its node to the front (unlink and relink: `O(1)` because the node knows both
neighbours); an insert past capacity removes the node at the back and its map entry.

```mermaid
flowchart LR
  M["hash map: key → node"] -.-> N1
  N1["newest"] <--> N2["…"] <--> N3["oldest: evicted next"]
```

Python's `collections.OrderedDict` packages exactly this pair (`move_to_end`, `popitem(last=False)`), and
`functools.lru_cache` uses the same idea in C. A **size-aware** cache evicts until the total size fits, which is the
prompt prefix cache with a token budget.

## Tries

A **trie** stores strings as paths from a root, one edge per character. All words with a given prefix sit in one
subtree, so "complete this prefix" is a walk of `|prefix|` steps plus a scan of the subtree. To answer "the top `k`
completions" fast, cache the answer at every node during insertion; that trades memory for constant-time queries.
A sorted list with binary search (`bisect`) is a compact alternative: all words with a prefix form a contiguous
block.

Tries come back in the string track: the Aho–Corasick automaton is a trie with failure links, and a suffix trie is a
trie of all suffixes.

## Incremental counts

When data changes a little at a time, update the counts that change instead of recounting. Byte-pair encoding is the
classic case: each merge changes the pair counts only around the positions where the merged pair occurred, so keeping
a map from pair to count (and from pair to positions) turns each merge from a full rescan into local work.

## In ML systems

KV and prefix caches in LLM serving, embedding caches, tokenizer training (BPE merges), vocabulary lookup, request
deduplication, and autocomplete in search boxes and code editors.

## Exercises in this track

[LRU cache](#/gym/algo/lru_cache), [Prompt prefix cache with a token budget](#/gym/algo/prefix_cache),
[Prefix suggestions](#/gym/algo/prefix_suggestions), [Autocomplete ranked by popularity](#/gym/algo/autocomplete_ranked)
and [Train a BPE tokenizer](#/gym/algo/bpe_train).

## Further reading

- Python's [`collections.OrderedDict`](https://docs.python.org/3/library/collections.html#collections.OrderedDict)
  and [`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache).
- Sedgewick and Wayne, *Algorithms*, section 3.4 "Hash Tables" and section 5.2 "Tries":
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/home/).
- Sennrich, Haddow and Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909),
  the paper that brought byte-pair encoding to NLP.
