# The repeating unit of a heartbeat log

**Level:** medium   **Teaches:** the prefix function, borders and periods, amortised analysis

## Task

A service writes one status character per second to a heartbeat log `s`. Healthy services repeat a fixed pattern. For
every moment `i = 1..n`, report the **shortest period** of what has been written so far, `s[:i]`: the smallest `p`
such that `s[j] == s[j + p]` for every `j` with `j + p < i`. (The whole prefix is always a period of itself, so the
answer is at most `i`; the pattern need not fit a whole number of times.)

## Arguments

| Name    | Type        | Role                                                  |
| ------- | ----------- | ----------------------------------------------------- |
| `s`     | `str`       | the log, lowercase letters, `1 <= len(s) <= 300,000`  |
| returns | `list[int]` | the shortest period of `s[:1]`, `s[:2]`, ..., `s[:n]` |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(string& s);
```

In Rust:

```rust
pub fn solve(s: String) -> Vec<usize>
```

## Rules

- A period may be longer than half the prefix: `abcab` has shortest period `3`.

## Example

```
s = "abaabab"
border (longest proper prefix that is also a suffix): a=0 ab=0 aba=1 abaa=1 abaab=2 abaaba=3 abaabab=2
period = length − border:                              1    2    2     3     3      3       5
result = [1, 2, 2, 3, 3, 3, 5]
```

## How to think about it

`p` is a period of a string of length `i` exactly when the string's prefix of length `i − p` equals its suffix of
that length: a **border**. So the shortest period is `i` minus the longest border. The prefix function `pi[i]`, the
longest proper border of `s[:i + 1]`, is computed left to right: try to extend the previous border by one character;
if the next character does not match, fall back to the border of that border, `pi[k − 1]`, and try again.

## Tests

One character, all the same character, no repetition at all, exact repeats, a repeat broken near the end, and random
logs from tiny alphabets up to 20,000 characters. Benchmark input: 300,000 characters of a Fibonacci-like word,
which has many long borders. `bench` fails if the median is over **1000 ms** in Python.
