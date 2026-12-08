# The longest passage two model outputs share

**Level:** hard   **Teaches:** suffix trees, Ukkonen's algorithm (active point, suffix links), generalised suffix trees

## Task

Two model outputs `a` and `b` look suspiciously alike. Return the length of the longest string that appears as a
contiguous substring of both.

## Arguments

| Name    | Type  | Role                                                                     |
| ------- | ----- | ------------------------------------------------------------------------ |
| `a`     | `str` | lowercase letters, `1 <= len <= 100,000`                                 |
| `b`     | `str` | lowercase letters, `1 <= len <= 100,000`                                 |
| returns | `int` | the length of the longest common substring (`0` if they share no letter) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(string& a, string& b);
```

In Rust:

```rust
pub fn solve(a: String, b: String) -> usize
```

## Example

```
a = "matmulkernel"   b = "fusedkernelop"
common substrings: "e", "l", "ke", "kernel", "rnel", ...
longest: "kernel"
result = 6
```

## How to think about it

A **suffix tree** is the suffix trie with every chain of single-child nodes squeezed into one edge labelled by a span
`(start, end)` of the text: `O(n)` nodes instead of `O(n²)`. Build it for `a + "#" + b + "$"`. A substring common to
both strings is a path from the root that continues into suffixes of `a` and of `b`, so the answer is the deepest
(by string length) internal node with leaves from both sides below it. **Ukkonen's algorithm** builds the tree in
`O(n)` reading the text left to right: leaves grow for free (their end is "the current end"), an **active point**
remembers where the next insertion goes, and **suffix links** jump from one internal node to the one for the string
without its first character.

## Tests

Identical strings, no common letter, one string inside the other, repeats inside each string, single letters, and
random pairs from small alphabets up to 5,000 characters each. Benchmark input: two 60,000-character strings sharing
planted passages. `bench` fails if the median is over **4000 ms** in Python.
