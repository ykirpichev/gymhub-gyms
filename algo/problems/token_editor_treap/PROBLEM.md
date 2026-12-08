# A token sequence editor (implicit treap)

**Level:** hard   **Teaches:** treaps, split and merge, implicit keys (positions), lazy reversal, subtree aggregates

## Task

A data-augmentation tool edits a sequence of token ids. Start from `tokens` and apply `ops` in order. Positions are 0-based and refer to the sequence as it is at that moment.

- `["insert", p, t]`: insert token `t` so that it ends up at position `p` (`0 <= p <= length`);
- `["erase", p]`: remove the token at position `p`;
- `["reverse", l, r]`: reverse the order of the tokens at positions `l .. r` (inclusive);
- `["sum", l, r]`: report the sum of the token ids at positions `l .. r` (inclusive).

Return the answers to every `sum`, in order.

## Arguments

| Name     | Type         | Role                                                   |
| -------- | ------------ | ------------------------------------------------------ |
| `tokens` | `list[int]`  | the starting sequence (may be empty)                   |
| `ops`    | `list[list]` | the edits and queries, always valid for the current length |
| returns  | `list[int]`  | one answer per `sum`                                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Op {
    char kind;  // 'i' ["insert", pos, value], 'e' ["erase", pos], 'r' ["reverse", l, r], 's' ["sum", l, r]
    int a;      // pos or l
    long long b;  // value or r (unused for erase)
};

vector<long long> solve(vector<int>& tokens, vector<Op>& ops);
```

In Rust:

```rust
pub enum Op {
    Insert(usize, i64),     // ["insert", pos, value]
    Erase(usize),           // ["erase", pos]
    Reverse(usize, usize),  // ["reverse", l, r]
    Sum(usize, usize),      // ["sum", l, r]
}

pub fn solve(tokens: Vec<i64>, ops: Vec<Op>) -> Vec<i64>
```

The starter defines `Op`; keep it as it is, because the tests build the `ops` list from it.

## Example

```
tokens = [5, 1, 4]
insert 1 9      [5, 9, 1, 4]
reverse 0 2     [1, 9, 5, 4]
sum 1 3     ->  18
erase 0         [9, 5, 4]
insert 3 2      [9, 5, 4, 2]
reverse 1 3     [9, 2, 4, 5]
sum 0 1     ->  11

result = [18, 11]
```

## How to think about it

A **treap** is a binary search tree whose nodes also carry random priorities and form a heap by priority, which keeps it balanced in expectation. Key the nodes **implicitly** by position: a node's position is the size of everything to its left. Two operations do all the work: `split(t, k)` cuts a tree into its first `k` tokens and the rest, and `merge(a, b)` joins two trees with all of `a` before all of `b`. An insert is split, merge, merge. A reverse is two splits, a lazy "reversed" flag on the middle tree, and two merges.

## Tests

An empty start, inserts at both ends, erasing down to empty, reversing single tokens and the whole sequence, nested reversals, and random streams. Benchmark input: 20,000 starting tokens and 20,000 operations. `bench` fails if the median is over **2000 ms** in Python. A plain Python list with slicing also passes at this size, because it moves memory at C speed; the point of the exercise is the treap, which stays `O(log n)` per edit at millions of tokens and lets you cut and paste whole ranges.
