# A lookup tree shaped by traffic

**Level:** hard   **Teaches:** interval dynamic programming, optimal binary search trees

## Task

A router keeps `n` model names in a static binary search tree, sorted by name, and you know how often each is asked
for: `freq[i]` lookups for the `i`-th name in sorted order. A lookup that ends at depth `d` (the root has depth 1)
costs `d` comparisons. Return the smallest total number of comparisons, `Σ freq[i] · depth(i)`, over all binary
search trees on these keys.

## Arguments

| Name    | Type        | Role                                                                               |
| ------- | ----------- | ---------------------------------------------------------------------------------- |
| `freq`  | `list[int]` | lookup counts in key order, `1 <= freq[i] <= 1000`, at most 200 keys; may be empty |
| returns | `int`       | the minimum total comparisons                                                      |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<int>& freq);
```

In Rust:

```rust
pub fn solve(freq: Vec<i64>) -> i64
```

## Rules

- Every key must be in the tree, in search-tree order: the tree's in-order walk is `0, 1, ..., n − 1`.

## Example

```
freq = [34, 8, 50]
root 2:  2 is depth 1, then 0 at depth 2, 1 at depth 3:  50 + 68 + 24 = 142
root 0:  0, then 2, then 1:                              34 + 100 + 24 = 158
root 1:  1, with 0 and 2 below:                          8 + 68 + 100 = 176
result = 142
```

## How to think about it

Whatever key `r` is the root, the keys left of it form its left subtree and the keys right of it its right subtree,
and each subtree should itself be optimal. Hanging a subtree one level deeper adds one comparison per lookup in it,
so for keys `i..j`:
`cost(i, j) = sum(freq[i..j]) + min over r of (cost(i, r − 1) + cost(r + 1, j))`. Fill it by interval length.
Putting the most frequent key at the root, greedily, is not always optimal.

## Tests

No keys, one key, equal frequencies, a case where the most frequent key must not be the root, and random sets up to
120 keys. Benchmark input: 200 keys. `bench` fails if the median is over **4000 ms** in Python.
