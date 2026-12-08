# Longest stretch with few distinct experts

**Level:** medium   **Teaches:** sliding windows with a counter, the "at most k distinct" pattern

## Task

A mixture-of-experts layer routed a sequence of tokens; `experts[i]` is the expert that token `i` went to. An expert's
weights must be resident to serve a token, and the cache holds `k` experts. Return the length of the **longest run of
consecutive tokens** that uses at most `k` distinct experts.

## Arguments

| Name      | Type        | Role                                     |
| --------- | ----------- | ---------------------------------------- |
| `experts` | `list[int]` | expert id per token; may be empty        |
| `k`       | `int`       | `>= 1`, the number of experts that fit    |
| returns   | `int`       | the longest run length (`0` for no tokens) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<int>& experts, int k);
```

In Rust:

```rust
pub fn solve(experts: Vec<i64>, k: usize) -> usize
```

## Example

```
experts = [4, 1, 4, 4, 2, 2, 4, 7, 7, 1]   k = 2
[4, 4, 2, 2, 4]  has experts {4, 2}  length 5
[4, 1, 4, 4]     has experts {4, 1}  length 4
result = 5
```

## How to think about it

Slide a window over the tokens with a count of each expert inside it. Grow it on the right; when it holds more than
`k` distinct experts, shrink it from the left until one expert's count drops to zero. The longest window seen is the
answer.

## Tests

No tokens, one expert throughout, `k` larger than the number of experts, every token a new expert, and random
inputs. Benchmark: 300,000 tokens over 64 experts with `k = 6`. `bench` fails if the median is over **1,500 ms** in
Python; recounting the experts of every window is far slower.
