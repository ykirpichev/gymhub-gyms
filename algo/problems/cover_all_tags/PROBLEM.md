# Shortest log window that covers every tag

**Level:** hard   **Teaches:** the minimum-window pattern, tracking how many requirements a window still misses

## Task

A distributed job emits a stream of log events, each a tag such as `"ckpt"`, `"eval"` or `"oom"`. An incident report
needs the **shortest run of consecutive events** that contains every tag in `required`, counting repeats: if
`required` lists `"retry"` twice, the window needs two `"retry"` events. Return its length, or `-1` if no window does.

## Arguments

| Name       | Type        | Role                                             |
| ---------- | ----------- | ------------------------------------------------ |
| `events`   | `list[str]` | the stream, in order                             |
| `required` | `list[str]` | the tags needed, with multiplicity; at least one |
| returns    | `int`       | the shortest window length, or `-1`              |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<string>& events, vector<string>& required);
```

In Rust:

```rust
pub fn solve(events: Vec<String>, required: Vec<String>) -> i64
```

## Example

```
events   = ["load", "eval", "ckpt", "load", "oom", "eval", "load", "ckpt"]
required = ["ckpt", "eval", "oom"]
["ckpt", "load", "oom", "eval"]   positions 2..5   length 4
["oom", "eval", "load", "ckpt"]   positions 4..7   length 4
result = 4
```

## How to think about it

Keep a window and, for each required tag, how many more of it the window still needs, plus one number: the total
still missing. Grow the window until nothing is missing, then shrink it from the left as long as nothing becomes
missing, recording the length each time.

## Tests

A single event, repeats in `required`, a tag that never appears, the answer at the very start or end, and random
inputs over a small tag alphabet. Benchmark: 300,000 events over 40 tags with 12 required. `bench` fails if the
median is over **2,000 ms** in Python; re-checking the whole requirement for every window is much slower.
