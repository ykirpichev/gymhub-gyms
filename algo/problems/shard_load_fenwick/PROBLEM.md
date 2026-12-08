# Shard load with a Fenwick tree

**Level:** medium   **Teaches:** Fenwick (binary indexed) trees, lowbit arithmetic, prefix sums under updates, descending the tree to find a rank

## Task

A tokenized dataset is split into `n` shards numbered `0 .. n-1`, all starting empty. Process `ops` in order:

- `["add", i, d]`: shard `i` gains `d` tokens (`d` can be negative; a shard never drops below 0);
- `["sum", l, r]`: report the total number of tokens in shards `l .. r` inclusive;
- `["find", k]`: if the shards are laid end to end, report the shard that holds the `k`-th token (`k >= 1`), that is the smallest `i` with `count[0] + ... + count[i] >= k`, or `-1` if there are fewer than `k` tokens.

Return the answers to every `sum` and `find`, in order. A data loader uses `find` to map a global sample index to a shard.

## Arguments

| Name    | Type         | Role                                                             |
| ------- | ------------ | ---------------------------------------------------------------- |
| `n`     | `int`        | number of shards, `>= 1`                                         |
| `ops`   | `list[list]` | `["add", i, d]`, `["sum", l, r]` with `l <= r`, or `["find", k]` |
| returns | `list[int]`  | one answer per `sum` and `find`                                  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Op {
    char kind;    // 'a' for ["add", i, d], 's' for ["sum", l, r], 'f' for ["find", k]
    long long x;  // i, l or k
    long long y;  // d or r (unused for find)
};

vector<long long> solve(int n, vector<Op>& ops);
```

In Rust:

```rust
pub enum Op {
    Add(usize, i64),    // ["add", i, d]
    Sum(usize, usize),  // ["sum", l, r]
    Find(i64),          // ["find", k]
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64>
```

The starter defines `Op`; keep it as it is, because the tests build the `ops` list from it.

## Example

```
n = 5
add 1 3      counts [0, 3, 0, 0, 0]
add 3 4      counts [0, 3, 0, 4, 0]
sum 0 2   -> 3
find 3    -> 1     tokens 1..3 live in shard 1
find 4    -> 3     token 4 is the first one in shard 3
add 1 -2     counts [0, 1, 0, 4, 0]
find 2    -> 3
sum 1 4   -> 5
find 6    -> -1    only 5 tokens

result = [3, 1, 3, 3, 5, -1]
```

## How to think about it

A plain array makes `add` `O(1)` and `sum` `O(n)`; a prefix-sum array does the opposite. A Fenwick tree stores in `tree[i]` the sum of a block of `lowbit(i)` elements ending at `i` (1-indexed), where `lowbit(i) = i & -i`. A prefix sum adds `O(log n)` blocks, and an update touches `O(log n)` blocks. `find` walks down from the largest power of two, keeping a running prefix: no binary search over `sum` calls needed.

## Tests

One shard, `find` with too few tokens, negative updates, `find` landing on the first and last shard, empty shards in between, and random streams. Benchmark input: `n = 100,000` shards and 150,000 mixed operations. `bench` fails if the median is over **1000 ms** in Python.
