# GPU reservation calendar (lazy segment tree)

**Level:** hard   **Teaches:** segment trees, lazy propagation, combining two aggregates (max and sum) under range updates

## Task

A cluster calendar has `n` hours numbered `0 .. n-1`, all starting with 0 GPUs booked. Process `ops` in order:

- `["add", l, r, x]`: a reservation books `x` more GPUs in every hour `l .. r` (or releases them, when `x < 0`);
- `["max", l, r]`: report the most GPUs booked in any single hour of `l .. r`;
- `["sum", l, r]`: report the total GPU-hours booked over `l .. r`.

All ranges include both ends. Return the answers to every `max` and `sum`, in order.

## Arguments

| Name    | Type         | Role                                                                       |
| ------- | ------------ | -------------------------------------------------------------------------- |
| `n`     | `int`        | number of hours, `>= 1`                                                    |
| `ops`   | `list[list]` | `["add", l, r, x]`, `["max", l, r]` or `["sum", l, r]`, `0 <= l <= r < n`  |
| returns | `list[int]`  | one answer per `max` and `sum`                                             |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Op {
    char kind;    // 'a' for ["add", l, r, x], 'm' for ["max", l, r], 's' for ["sum", l, r]
    int l, r;
    long long x;  // only for add
};

vector<long long> solve(int n, vector<Op>& ops);
```

In Rust:

```rust
pub enum Op {
    Add(usize, usize, i64), // ["add", l, r, x]
    Max(usize, usize),      // ["max", l, r]
    Sum(usize, usize),      // ["sum", l, r]
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64>
```

The starter defines `Op`; keep it as it is, because the tests build the `ops` list from it.

## Rules

- Bookings can go negative in the middle of a stream; just apply the arithmetic.

## Example

```
n = 6
add 1 3 4      booked [0, 4, 4, 4, 0, 0]
add 2 5 2      booked [0, 4, 6, 6, 2, 2]
max 0 1    ->  4
sum 1 4    ->  18
add 0 2 -1     booked [-1, 3, 5, 6, 2, 2]
max 0 5    ->  6
sum 0 0    ->  -1

result = [4, 18, 6, -1]
```

## How to think about it

A segment tree keeps the max and the sum of every node's range. A range update must not touch all `r - l + 1` leaves. Instead, when an update covers a node's whole range, update that node's aggregates directly (max grows by `x`, sum grows by `x` times the length) and leave a **lazy tag** "add `x` to everything below". Push the tag down to the children only when a later operation needs to go inside that node.

## Tests

One hour, updates and queries covering everything, single-hour ranges, negative bookings, and random streams. Benchmark input: `n = 50,000` hours and 50,000 operations with long ranges. `bench` fails if the median is over **3000 ms** in Python.
