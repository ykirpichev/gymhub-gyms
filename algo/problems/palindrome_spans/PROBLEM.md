# Mirror-image spans in a genome read

**Level:** hard   **Teaches:** Manacher's algorithm, odd and even centres, reusing mirrored information

## Task

A sequencing pipeline flags reads with long reverse-symmetric stretches. For a read `s`, return three numbers:
the number of palindromic substrings (counted by position, so two equal palindromes at different places count
twice, and every single character counts), and the start and length of the longest palindromic substring, taking the
leftmost if several are equally long.

## Arguments

| Name    | Type        | Role                                        |
| ------- | ----------- | ------------------------------------------- |
| `s`     | `str`       | lowercase letters, `1 <= len(s) <= 300,000` |
| returns | `list[int]` | `[count, start, length]`                    |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(string& s);
```

In Rust:

```rust
pub fn solve(s: String) -> Vec<i64>
```

Return `{count, start, length}` as `vector<long long>` in C++ and `Vec<i64>` in Rust.

## Rules

- The count can pass 2³¹ in the benchmark.

## Example

```
s = "abacabba"
palindromes: 8 single letters, then "aba", "aca", "bacab", "bb", "abba"
count = 8 + 5 = 13
longest: "bacab", start 1, length 5 ("abba" at 4 is shorter)
result = [13, 1, 5]
```

## How to think about it

Every palindrome has a centre: a character (odd length) or a gap between two (even length). Expanding around every
centre is `O(n²)` on `aaaa…a`. **Manacher's algorithm** keeps the palindrome `[l, r]` reaching furthest right. For a
centre `i` inside it, the mirror centre `l + r − i` has a known radius, and inside `[l, r]` the two sides look the
same, so `i`'s radius is at least `min(radius of the mirror, r − i + 1)`. Only expansion beyond `r` costs anything,
and `r` only moves right. The number of palindromes centred at `i` equals its radius, so the count is the sum of all
radii.

## Tests

One letter, all the same letter, no palindrome longer than one, even and odd longest palindromes, ties (leftmost
wins), and random reads from small alphabets up to 20,000 characters. Benchmark input: 300,000 characters with long
palindromic stretches. `bench` fails if the median is over **2000 ms** in Python.
