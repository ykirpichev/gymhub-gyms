# Every way to split a word into tokens

**Level:** medium   **Teaches:** backtracking that returns all solutions, memoizing dead ends

## Task

A tokenizer debugger wants every way to write `text` as a sequence of pieces from `vocab`. Return all segmentations,
each as its pieces joined by single spaces, sorted in ascending (lexicographic) string order. Return an empty list if
there is none.

## Arguments

| Name    | Type        | Role                                                    |
| ------- | ----------- | ------------------------------------------------------- |
| `text`  | `str`       | lowercase letters, `1 <= len(text) <= 60`               |
| `vocab` | `list[str]` | non-empty pieces of lowercase letters; may repeat       |
| returns | `list[str]` | the segmentations, sorted; at most a few thousand in the tests |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<string> solve(string& text, vector<string>& vocab);
```

In Rust:

```rust
pub fn solve(text: String, vocab: Vec<String>) -> Vec<String>
```

## Example

```
text  = "unbreakable"
vocab = ["un", "break", "able", "unb", "reak", "a", "ble", "breakable"]
result = ["un break a ble", "un break able", "un breakable", "unb reak a ble", "unb reak able"]
```

## How to think about it

At position `i`, try every vocabulary piece that matches the text there, and recurse from the end of that piece.
Many different paths reach the same position, so remember, for each position, the list of segmentations of the rest
of the text (often empty: a dead end).

## Tests

No segmentation, a single piece, a vocabulary with duplicates, overlapping pieces, and texts where most paths are dead
ends. Benchmark: a text of 60 characters where thousands of prefixes lead to a suffix that cannot be split. `bench`
fails if the median is over **1,000 ms** in Python; backtracking without memoization explores billions of paths.
