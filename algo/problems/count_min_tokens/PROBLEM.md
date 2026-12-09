# Approximate token counts in fixed memory

**Level:** medium   **Teaches:** count-min sketch, one-sided error, conservative update

## Task

A serving fleet counts how often each prompt-prefix id is requested, in a fixed `d × w` table of counters (all 0).
Item `x` maps to column `col_r(x) = mix64((mix64(x) + r) mod 2⁶⁴) mod w` in row `r`. An op `[0, x, c]` adds `c`; an op
`[1, x]` asks for the estimate `min over rows r of table[r][col_r(x)]`. With `conservative = 0` an add increases all
`d` counters by `c`. With `conservative = 1` it first computes the current estimate `e` of `x`, then raises each of
the `d` counters to `max(counter, e + c)`. Return the answers to the queries in order.

## Arguments

| Name           | Type              | Role                                                                                    |
| -------------- | ----------------- | --------------------------------------------------------------------------------------- |
| `ops`          | `list[list[int]]` | `[0, x, c]` adds and `[1, x]` queries, up to 150,000; `0 <= x < 2^62`, `1 <= c <= 1000` |
| `d`            | `int`             | rows, `1 <= d <= 8`                                                                     |
| `w`            | `int`             | counters per row, `1 <= w <= 2^20`                                                      |
| `conservative` | `int`             | `0` for the plain update, `1` for the conservative update                               |
| returns        | `list[int]`       | the estimate per query                                                                  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<long long>>& ops, int d, int w, int conservative);
```

In Rust:

```rust
pub fn solve(ops: Vec<Vec<u64>>, d: usize, w: usize, conservative: i64) -> Vec<u64>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.

## Example

```
ops = [[0, 8, 1], [0, 15, 4], [0, 10, 1], [0, 8, 2], [1, 8], [1, 15], [1, 10]]   d = 2   w = 4
conservative = 0 -> [3, 4, 4]
conservative = 1 -> [3, 4, 3]
true counts are 3, 4 and 1: item 10 collides with heavier items in both rows; the conservative
update did not raise the shared counters as far, so its estimate is closer, and neither is ever below the truth
```

## How to think about it

Every counter an item touches holds its true count plus whatever collided with it, so each row **overestimates**
and the minimum over rows is the best guess. With `w = ⌈e/ε⌉` and `d = ⌈ln(1/δ)⌉` the estimate exceeds the truth by
more than `ε·n` with probability at most `δ`, independently of how many distinct items there are. The conservative
update keeps that guarantee and is much tighter in practice: a counter that is already above the new estimate does
not need to grow.

## Tests

`w = 1` (every item collides), `d = 1`, queries for unseen items, both update rules on the same stream, and Zipf
streams. Benchmark: 150,000 ops (two thirds adds) with `d = 5`, `w = 2^14`, conservative update. `bench` fails if the
median is over **3000 ms** in Python.
