# Longest memorized span (suffix automaton)

**Level:** hard   **Teaches:** suffix automata (states, transitions, suffix links, cloning), streaming a second string through an automaton

## Task

A memorization audit compares a model's `output` with a training document `doc`. Return the longest string that appears in both as a contiguous substring. If several have the maximum length, return the one whose occurrence in `output` **ends first**. If they share no letter, return `""`.

## Arguments

| Name     | Type  | Role                                    |
| -------- | ----- | --------------------------------------- |
| `doc`    | `str` | lowercase letters, `len >= 1`           |
| `output` | `str` | lowercase letters, `len >= 1`           |
| returns  | `str` | the longest common substring (see tie rule) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
string solve(string& doc, string& output);
```

In Rust:

```rust
pub fn solve(doc: String, output: String) -> String
```

## Example

```
doc    = "thequickbrownfox"
output = "aquickbrowndogandaquickfox"

common substrings include "quickbrown" (10), "quick" (5), "fox" (3)
"quickbrown" ends at output position 10

result = "quickbrown"

doc = "abcd", output = "xbcyab"   ->  "bc"     ("bc" ends at 2, "ab" at 5: both length 2, "bc" ends first)
```

## How to think about it

A **suffix automaton** of `doc` is the smallest automaton that accepts exactly the suffixes of `doc`; every substring of `doc` is a path from the start state. It has at most `2n` states and `3n` transitions and is built online, one letter at a time. Then read `output` letter by letter, keeping the current state and the length `l` of the longest suffix of what you have read that is a substring of `doc`. On a missing transition, follow suffix links (which drop letters from the front) until the letter can be read. The best `l` seen is the answer's length.

## Tests

No common letter, identical strings, one string inside the other, ties (the earliest end in `output` wins), repeated letters, and random strings with planted shared passages. Benchmark input: a 100,000-letter document and a 100,000-letter output sharing a passage of a few hundred letters. `bench` fails if the median is over **1200 ms** in Python.
