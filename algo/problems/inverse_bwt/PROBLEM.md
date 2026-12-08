# Unpack a Burrows-Wheeler shard

**Level:** hard   **Teaches:** the Burrows-Wheeler transform, the LF mapping, why BWT compresses

## Task

A log archive stores each text shard as its **Burrows-Wheeler transform**: append a sentinel `$` to the text, write
down all rotations of the result, sort them, and keep the last character of each sorted rotation, top to bottom.
`$` sorts before every other character. Given that last column, return the original text (without `$`).

## Arguments

| Name    | Type  | Role                                                                              |
| ------- | ----- | --------------------------------------------------------------------------------- |
| `last`  | `str` | the transform: the text's characters plus exactly one `$`, at most 10⁶ characters |
| returns | `str` | the original text                                                                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
string solve(string& last);
```

In Rust:

```rust
pub fn solve(last: String) -> String
```

## Rules

- Text characters are lowercase letters, digits and `_.,-`, all of which sort after `$`.

## Example

```
text = "banana"  ->  rotations of "banana$", sorted:
$banana
a$banan
ana$ban
anana$b
banana$
na$bana
nana$ba
last column: "annb$aa"
solve("annb$aa") = "banana"
```

## How to think about it

Sorting the last column gives the first column. The key fact: the `k`-th occurrence of a character in the last column
and the `k`-th occurrence of that character in the first column are **the same character of the text** (rows that
end in `c` are ordered by what follows `c`, and so are rows that start with `c`). That gives the LF mapping:
`LF(i) = first[c] + rank(i)`, where `c = last[i]`, `first[c]` is the first row starting with `c`, and `rank(i)`
counts `c`s above row `i` in the last column. Row `0` starts with `$`, so its last character is the text's last
character; stepping `LF` walks the text backwards.

## Tests

A single character, one repeated character, every character distinct, the example, and texts from small alphabets up
to 20,000 characters. Benchmark input: a 300,000-character text. `bench` fails if the median is over **4000 ms** in
Python.
