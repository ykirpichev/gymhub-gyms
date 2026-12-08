# Shortest run of batches that reaches a token target

**Level:** medium   **Teaches:** variable-size sliding windows, why positive values make shrinking safe

## Task

`tokens[i]` is the number of tokens in training batch `i`. Return the length of the **shortest** run of consecutive
batches whose tokens add up to at least `target`, or `0` if no run does.

## Arguments

| Name     | Type        | Role                                   |
| -------- | ----------- | -------------------------------------- |
| `tokens` | `list[int]` | tokens per batch, each `>= 1`; may be empty |
| `target` | `int`       | `>= 1`                                 |
| returns  | `int`       | the shortest length, or `0`            |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<int>& tokens, long long target);
```

In Rust:

```rust
pub fn solve(tokens: Vec<i64>, target: i64) -> usize
```

## Example

```
tokens = [3, 1, 4, 1, 5, 9, 2, 6]   target = 15
[5, 9, 2] = 16  (length 3)   [9, 2, 6] = 17  (length 3)   no two neighbours reach 15
result = 3
```

## How to think about it

Grow a window by moving its right end. As soon as its sum reaches the target, record its length and shrink it from
the left while it still reaches the target. Every value is positive, so shrinking only lowers the sum and growing only
raises it: no window you skip could have been shorter.

## Tests

Empty input, a single batch that reaches the target alone, the whole list needed, no run that reaches the target, and
random inputs. Benchmark: 500,000 batches. `bench` fails if the median is over **1,200 ms** in Python; trying every
start and end is quadratic.
