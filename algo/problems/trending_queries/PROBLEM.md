# Trending queries

**Level:** medium   **Teaches:** hash-map counting, top-k with a heap, multi-key ranking

## Task

A search box logs `[t, query]` pairs (`t` in seconds, not necessarily in order). To show "trending now", count each query's occurrences in the window `(now - window, now]` and return the `k` best queries:

1. more occurrences in the window first;
2. on a tie, the query used **more recently** (its latest time in the window is larger) first;
3. on a further tie, plain string order (`"GPU" < "gpu"`).

Queries with no occurrence in the window are never returned. If fewer than `k` qualify, return them all.

## Arguments

| Name     | Type        | Role                                      |
| -------- | ----------- | ----------------------------------------- |
| `log`    | `list[list]` | `[t, query]` pairs, `t` an `int`, `query` a `str` |
| `now`    | `int`       | the current time                          |
| `window` | `int`       | window length, `>= 1`                     |
| `k`      | `int`       | how many to return, `>= 1`                |
| returns  | `list[str]` | at most `k` queries, best first           |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<string> solve(vector<pair<int, string>>& log, int now, int window, int k);
```

In Rust:

```rust
pub fn solve(log: Vec<(i64, String)>, now: i64, window: i64, k: usize) -> Vec<String>
```

In C++ each log entry is a `pair<int, string>`; in Rust a tuple `(t, query)`.

## Example

```
log = [[1, "lora"], [3, "rope"], [5, "lora"], [6, "rope"], [8, "moe"], [9, "rope"], [9, "lora"], [12, "moe"]]
now = 10, window = 6: the window is (4, 10]
in the window: lora at 5, 9    rope at 6, 9    moe at 8    (12 is in the future, 1 and 3 are too old)
lora and rope tie on 2 and on latest time 9: string order puts "lora" first
result (k = 2) = ["lora", "rope"]
```

## How to think about it

One pass with two dictionaries gives each query's count and latest time in the window. Then you need the `k` best of `m` distinct queries. Sorting all of them is `O(m log m)`; a heap of size `k` (`heapq.nsmallest` with a key) is `O(m log k)`, which matters when `k` is small and the vocabulary is huge.

## Tests

An empty log, nothing in the window, `k` larger than the number of queries, both edges of the window, ties on count and time, an unsorted log, case-sensitive queries, and random logs up to 5,000 entries. Benchmark input: 300,000 entries over 50,000 distinct queries with `k = 20`. `bench` fails if the median is over **900 ms** in Python.
