# Route cache keys to shards as nodes come and go

**Level:** medium   **Teaches:** consistent hashing, virtual nodes, ordered maps and successor queries

## Task

A KV-cache tier routes each key to a node with **consistent hashing**. Node `u` owns `v` points on a ring of 64-bit
positions, at `mix64(u·1024 + j)` for `j = 0..v−1`. A key `x` goes to the node owning the first point at position
`≥ mix64(x)`, wrapping to the smallest position if there is none. Process `ops`: `[0, u]` adds node `u` (not present),
`[1, u]` removes node `u` (present), `[2, x]` asks for the owner of key `x` (`−1` if the ring is empty). Return the
answers to the lookups.

## Arguments

| Name    | Type              | Role                                                              |
| ------- | ----------------- | ----------------------------------------------------------------- |
| `ops`   | `list[list[int]]` | up to 200,000 ops; node ids `0 <= u < 2^40`, keys `0 <= x < 2^62` |
| `v`     | `int`             | points per node, `1 <= v <= 1000`                                 |
| returns | `list[int]`       | the owner per lookup                                              |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<long long>>& ops, int v);
```

In Rust:

```rust
pub fn solve(ops: Vec<Vec<u64>>, v: u64) -> Vec<i64>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.
- Point positions are distinct in every test.

## Example

```
ops = [[2, 1], [0, 1], [0, 2], [2, 1], [2, 2], [2, 3], [1, 1], [2, 1], [2, 2], [2, 3]]   v = 3
empty ring -> -1; with nodes 1 and 2 the keys split; after removing node 1 every key goes to 2
result = [-1, 1, 1, 2, 2, 2, 2]
```

## How to think about it

With `hash(x) mod n`, changing `n` moves almost every key, and every cache misses at once. On a ring, a node only
owns the arcs that end at its points: adding a node takes over pieces of its neighbours' arcs, removing one hands its
arcs to the next points, and every other key stays put, about `1/n` of the keys move. A single point per node gives
very uneven arcs; `v` virtual points per node average them out (load spread about `1/√v`). The data structure is an
ordered set of positions with a **successor query**.

## Tests

Lookups on an empty ring, one node, `v = 1`, a node added after being removed, removals down to empty, and random
streams. Benchmark: 300 nodes with `v = 100` added and some removed, interleaved with about 200,000 lookups. `bench`
fails if the median is over **3000 ms** in Python.
