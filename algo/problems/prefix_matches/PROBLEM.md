# How much of the system prompt leaked here?

**Level:** medium   **Teaches:** the Z-function, reusing matches inside a window, string matching

## Task

A red-team script checks model output `log` for copies of the secret system prompt `prompt`. For every position `j`
of `log`, return the length of the longest prefix of `prompt` that `log` contains starting at `j`: the largest `k`
with `log[j:j + k] == prompt[:k]`.

## Arguments

| Name     | Type        | Role                                                     |
| -------- | ----------- | -------------------------------------------------------- |
| `prompt` | `str`       | lowercase letters, digits and `_`, `1 <= len <= 100,000` |
| `log`    | `str`       | same characters, `0 <= len <= 300,000`                   |
| returns  | `list[int]` | one length per position of `log`                         |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(string& prompt, string& log);
```

In Rust:

```rust
pub fn solve(prompt: String, log: String) -> Vec<usize>
```

## Example

```
prompt = "tool_call"
log    = "atool_tootool_call"
at 1: "tool_" then 't' != 'c'   -> 5
at 6: "too" then 't' != 'l'     -> 3
at 9: "tool_call"               -> 9
result = [0, 5, 0, 0, 0, 0, 3, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0]
```

## How to think about it

Comparing from scratch at every position is `O(|log| · |prompt|)` on repetitive text. The **Z-function** of a
string `w` gives, for each `i`, the length of the longest common prefix of `w` and `w[i:]`. Run it on
`prompt + "#" + log`: the separator stops every match at the end of the prompt, and the entries after it are exactly
the answers. It runs in linear time by remembering the match window `[l, r)` that reaches furthest right: inside it,
`w[i:]` starts with a copy of `w[i − l:]`, whose value is already known.

## Tests

A log without matches, an empty log, a prompt longer than the log, the prompt repeated back to back, overlapping
partial matches, a single-letter alphabet, and random strings up to 50,000 characters. Benchmark input: a 1,000
character prompt and a 300,000 character log made of near-copies of it. `bench` fails if the median is over
**1000 ms** in Python.
