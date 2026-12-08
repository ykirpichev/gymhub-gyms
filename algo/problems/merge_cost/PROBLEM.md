# Cheapest way to merge checkpoint shards

**Level:** medium   **Teaches:** Huffman's algorithm, greedy with a min-heap, why small things should be merged first

## Task

A checkpoint is saved as `len(sizes)` shard files with the given sizes (in MB). A tool merges **two files at a time**
into one; merging files of sizes `a` and `b` costs `a + b` (it reads and writes that much) and produces a file of size
`a + b`. Return the smallest total cost to end up with a single file.

## Arguments

| Name    | Type        | Role                                   |
| ------- | ----------- | -------------------------------------- |
| `sizes` | `list[int]` | at least one size, each `>= 1`         |
| returns | `int`       | the minimum total cost (`0` for one file) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<int>& sizes);
```

In Rust:

```rust
pub fn solve(sizes: Vec<i64>) -> i64
```

## Example

```
sizes = [4, 8, 6, 12]
merge 4 + 6 = 10      cost 10     files [8, 10, 12]
merge 8 + 10 = 18     cost 18     files [12, 18]
merge 12 + 18 = 30    cost 30     files [30]
total = 58

merging in the given order instead: 4+8=12, 12+6=18, 18+12=30 -> 12 + 18 + 30 = 60
result = 58
```

## How to think about it

Every byte is paid for once per merge it takes part in, so files merged early are paid for many times. Keep the small
files for the early merges: always merge the two smallest files you currently have.

## Tests

One file, two files, equal sizes, one huge file among small ones, and random inputs. Benchmark: 200,000 shards.
`bench` fails if the median is over **1,500 ms** in Python; re-sorting the list after every merge is quadratic.
