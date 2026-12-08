# Feature flag constraints (2-SAT)

**Level:** hard   **Teaches:** 2-satisfiability, implication graphs, strongly connected components, reading an assignment off the condensation

## Task

A model server has `n` boolean feature flags, numbered `1 .. n`. Each rule says "at least one of these two must hold", where a condition is a flag being on or off. Write a condition as an integer: `k` means "flag `k` is on", `-k` means "flag `k` is off". So `[3, -5]` reads "flag 3 is on, or flag 5 is off (or both)".

Return a setting of all flags that satisfies every rule, as a list of `n` booleans (index `i` holds flag `i + 1`), or an empty list if no setting can satisfy them all.

## Arguments

| Name      | Type              | Role                                                          |
| --------- | ----------------- | ------------------------------------------------------------- |
| `n`       | `int`             | number of flags, `>= 1`                                       |
| `clauses` | `list[list[int]]` | `[a, b]`: rule "`a` or `b`", with `1 <= abs(a), abs(b) <= n`  |
| returns   | `list[bool]`      | a satisfying setting of length `n`, or `[]` if there is none  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<bool> solve(int n, vector<vector<int>>& clauses);
```

In Rust:

```rust
pub fn solve(n: usize, clauses: Vec<(i64, i64)>) -> Vec<bool>
```

## Rules

- Any satisfying setting is accepted; the grader checks every rule against your answer.
- `[a, a]` forces condition `a`. `[a, -a]` always holds.
- Flags that no rule mentions can be set either way.

## Example

```
n = 3
clauses = [[1, 2], [-1, 3], [-2, -3], [-1, -2]]
  flag 1 or flag 2
  flag 1 off, or flag 3
  flag 2 off, or flag 3 off
  not both 1 and 2

one answer: [True, False, True]    (1 on, 2 off, 3 on)
check: 1 or 2 ✓   (1 off) or 3 ✓   (2 off) or (3 off) ✓   not both 1 and 2 ✓

n = 1, clauses = [[1, 1], [-1, -1]]   ->  []   (flag 1 must be on and off)
```

## How to think about it

"`a` or `b`" is the same as two implications: if `a` is false then `b` must be true, and if `b` is false then `a` must be true. Build a graph with a node for each of the `2n` conditions and those implication edges. If a condition and its opposite can reach each other, the rules are contradictory. Otherwise the strongly connected components, in topological order, tell you which side of each flag to pick.

## Tests

Forced flags, tautologies, contradictions found only through long implication chains, unused flags, and random satisfiable and unsatisfiable rule sets. Benchmark input: `n = 100,000` flags and 200,000 rules that a hidden setting satisfies. `bench` fails if the median is over **2500 ms** in Python.
