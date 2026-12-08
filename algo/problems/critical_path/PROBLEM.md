# Critical path of a compute graph

**Level:** medium   **Teaches:** topological order (Kahn's algorithm), longest paths in a DAG, cycle detection, path reconstruction

## Task

A compute graph lists its ops as `[name, duration, deps]`: an op can start once every op in `deps` has finished, and there are as many workers as needed, so independent ops run in parallel. Return `[makespan, path]`:

- `makespan`: the time at which the last op finishes, starting from time 0.
- `path`: the **critical path**, the chain of ops that sets the makespan, from first to last. Start from the op that finishes last, and repeatedly step to the dependency that finished latest. On a tie, take the smallest name, both for the last op and at every step.

If the dependencies contain a cycle or name an op that doesn't exist, no schedule exists: return `[-1, []]`. With no ops, return `[0, []]`.

## Arguments

| Name    | Type         | Role                                                                     |
| ------- | ------------ | ------------------------------------------------------------------------ |
| `ops`   | `list[list]` | `[name, duration, deps]`: unique `str` names, `int` duration `>= 0`, `deps` a list of names |
| returns | `list`       | `[makespan, path]`                                                       |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
pair<long long, vector<string>> solve(vector<tuple<string, int, vector<string>>>& ops);
```

In Rust:

```rust
pub fn solve(ops: Vec<(String, i64, Vec<String>)>) -> (i64, Vec<String>)
```

In C++ each op is a `tuple<string, int, vector<string>>` (name, duration, deps); in Rust a tuple `(String, i64, Vec<String>)`. Return `[makespan, path]` as a `pair` or a tuple.

## Example

```
ops = [["embed", 2, []], ["attn", 5, ["embed"]], ["mlp", 4, ["embed"]],
       ["norm", 1, ["attn", "mlp"]], ["head", 3, ["norm"]], ["loss", 1, ["head", "embed"]]]
finish: embed 2, attn 7, mlp 6, norm 8, head 11, loss 12
loss waits for head (11) more than for embed (2); norm waits for attn (7) more than for mlp (6)
result = [12, ["embed", "attn", "norm", "head", "loss"]]
```

## How to think about it

An op's finish time is its duration plus the latest finish among its dependencies, so you need the dependencies' finish times first: process ops in topological order. Kahn's algorithm gives that order by repeatedly taking ops whose remaining dependency count is zero, and if it gets stuck before every op is processed, the rest of the graph is a cycle. Remember for each op which dependency set its start time; following those links back from the last op gives the critical path.

## Tests

No ops, one op, parallel ops, a tie between dependencies, zero-duration ops, a cycle, an unknown dependency, a self-loop, and random graphs up to 3,000 ops (one with a cycle). Benchmark input: a random DAG of 100,000 ops. `bench` fails if the median is over **2,000 ms** in Python.
