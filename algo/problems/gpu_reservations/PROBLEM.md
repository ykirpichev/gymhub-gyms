# Daily GPU usage from reservations

**Level:** medium   **Teaches:** difference arrays, range updates in O(1), prefix sums to read them back

## Task

A cluster plans `days` days, numbered `0` to `days - 1`. Each reservation `[start, end, gpus]` holds `gpus` GPUs on
every day `start <= d < end`. Return a list with the total number of GPUs reserved on each day.

## Arguments

| Name           | Type              | Role                                                        |
| -------------- | ----------------- | ----------------------------------------------------------- |
| `days`         | `int`             | `>= 1`                                                      |
| `reservations` | `list[list[int]]` | `[start, end, gpus]` with `0 <= start < end <= days`, `gpus >= 1` |
| returns        | `list[int]`       | `days` numbers, the usage of each day                       |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(int days, vector<vector<int>>& reservations);
```

In Rust:

```rust
pub fn solve(days: usize, reservations: Vec<(usize, usize, i64)>) -> Vec<i64>
```

## Example

```
days = 6   reservations = [[0, 3, 8], [2, 5, 4], [4, 6, 2]]
diff   = [8, 0, 4, -8, 2, -4]       +gpus at start, -gpus at end (ignored when end = days)
usage  = [8, 8, 12, 4, 6, 2]        running sum of diff
```

## How to think about it

Adding `gpus` to every day of a range is slow when ranges are long. Instead record only where the usage **changes**:
`+gpus` at `start` and `-gpus` at `end`. A running sum over those changes rebuilds the usage of every day.

## Tests

No reservations, a reservation over the whole plan, ranges ending on the last day, many identical ranges, and random
inputs. Benchmark: 500,000 days and 200,000 reservations, many of them long. `bench` fails if the median is over
**1,500 ms** in Python; adding each reservation day by day touches billions of entries.
