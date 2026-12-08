# Filter log lines without catastrophic backtracking

**Level:** hard   **Teaches:** regular expressions, Thompson's NFA construction, simulating nondeterminism

## Task

An alerting rule is a small regular expression. Return, for each log line, whether the **whole** line matches.
Patterns use:

- a literal character (letters, digits, `_`, `-`, `:`, `/`, `=`), or `.` for any one character;
- `*` after an item: zero or more repetitions of it;
- `|` between alternatives, and parentheses for grouping.

An alternative may be empty: `(a|)` matches `a` or nothing. Patterns are well-formed: parentheses balance, and `*`
always follows a character, `.`, `)` or another `*`.

Some rules are nasty for backtracking matchers, such as `(a|aa)*b` on a long run of `a`s. Your matcher must stay
fast on them.

## Arguments

| Name      | Type         | Role                                                              |
| --------- | ------------ | ----------------------------------------------------------------- |
| `pattern` | `str`        | the rule, at most 80 characters                                   |
| `lines`   | `list[str]`  | log lines, each at most 400 characters, without `|*()` characters |
| returns   | `list[bool]` | whether each line matches the whole pattern                       |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<bool> solve(string& pattern, vector<string>& lines);
```

In Rust:

```rust
pub fn solve(pattern: String, lines: Vec<String>) -> Vec<bool>
```

Return `vector<bool>` in C++ and `Vec<bool>` in Rust.

## Rules

- Write the matcher yourself; a backtracking library engine times out on the benchmark anyway.

## Example

```
pattern = "gpu(0|1)*:(oom|ecc)"
"gpu01:oom" -> true
"gpu:ecc"   -> true    (zero repetitions)
"gpu2:oom"  -> false
"gpu0:oomx" -> false   (must match the whole line)
result = [true, true, false, false]
```

## How to think about it

A backtracking matcher tries one way to match, and on failure goes back and tries another; with nested choices that
is exponential. Instead build a **nondeterministic automaton** (NFA) from the pattern: states joined by character
edges and empty edges. Then read the line once, keeping the **set** of all states the automaton could be in: after each
character, follow the matching character edges, then add everything reachable by empty edges. The line matches if the
final set contains the accept state. Every state is in the set at most once, so this is `O(m)` per character.

## Tests

Empty pattern and empty lines, `.`, nested stars and groups, empty alternatives, and patterns built to make
backtracking explode. Benchmark input: 6 patterns × 300 lines of up to 400 characters each, half of them
pathological. `bench` fails if the median is over **8000 ms** in Python.
