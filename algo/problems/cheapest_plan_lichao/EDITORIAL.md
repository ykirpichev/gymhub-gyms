#### The idea
The **convex hull trick** speeds up DP transitions of the form `dp[i] = min over j (a[j]·x[i] + b[j])`: each `j` is a
line, each `i` a query. When slopes arrive sorted, a deque of hull lines works; when they don't, or inserts and
queries interleave, a **Li Chao tree** keeps it simple: `O(log C)` per operation, at most one line per node, `O(n)`
nodes created.

```mermaid
flowchart TB
    R["[-10^6, 10^6]: line best at 0"] --> L["[-10^6, 0]"]
    R --> Rt["[1, 10^6]"]
    L --> LL["..."]
```

#### A solution
```python
LO, HI = -10**6, 10**6


def solve(ops):
    line = [None]                  # node 0 is the root over [LO, HI]
    left, right = [0], [0]         # child indices (0: none yet)

    def value(f, x):
        return f[0] * x + f[1]

    out = []
    for op in ops:
        if op[0] == 0:             # insert y = k·x + m
            f, node, lo, hi = (op[1], op[2]), 0, LO, HI
            while True:
                g = line[node]
                if g is None:
                    line[node] = f
                    break
                mid = (lo + hi) // 2
                if value(f, mid) < value(g, mid):
                    line[node], f = f, g          # keep the winner at mid here, push the loser down
                    g = line[node]
                if lo == hi:
                    break
                if value(f, lo) < value(g, lo):   # the loser can only win on one side of mid
                    if not left[node]:
                        line.append(None); left.append(0); right.append(0)
                        left[node] = len(line) - 1
                    node, hi = left[node], mid
                elif value(f, hi) < value(g, hi):
                    if not right[node]:
                        line.append(None); left.append(0); right.append(0)
                        right[node] = len(line) - 1
                    node, lo = right[node], mid + 1
                else:
                    break
        else:                      # minimum at x over all lines so far
            x, node, lo, hi = op[1], 0, LO, HI
            best = None
            while node or best is None:
                g = line[node]
                if g is not None:
                    y = value(g, x)
                    best = y if best is None or y < best else best
                mid = (lo + hi) // 2
                if x <= mid:
                    node, hi = left[node], mid
                else:
                    node, lo = right[node], mid + 1
                if not node:
                    break
            out.append(best)
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Li Chao tree over integer x in [-10^6, 10^6], children created on demand.
struct Line { long long k, m; bool set; };

vector<long long> solve(vector<vector<long long>>& ops) {
    const long long LO = -1000000, HI = 1000000;
    vector<Line> line(1, {0, 0, false});
    vector<int> left(1, 0), right(1, 0);
    auto at = [](const Line& f, long long x) { return f.k * x + f.m; };
    auto child = [&](vector<int>& side, int node) {
        if (!side[node]) {
            line.push_back({0, 0, false}), left.push_back(0), right.push_back(0);
            side[node] = line.size() - 1;
        }
        return side[node];
    };
    vector<long long> out;
    for (auto& op : ops) {
        if (op[0] == 0) {
            Line f = {op[1], op[2], true};
            int node = 0;
            long long lo = LO, hi = HI;
            while (true) {
                if (!line[node].set) { line[node] = f; break; }
                long long mid = lo + (hi - lo) / 2;
                if (at(f, mid) < at(line[node], mid)) swap(line[node], f);
                if (lo == hi) break;
                if (at(f, lo) < at(line[node], lo)) node = child(left, node), hi = mid;
                else if (at(f, hi) < at(line[node], hi)) node = child(right, node), lo = mid + 1;
                else break;
            }
        } else {
            long long x = op[1], lo = LO, hi = HI, best = 0;
            bool any = false;
            int node = 0;
            while (true) {
                if (line[node].set) {
                    long long y = at(line[node], x);
                    if (!any || y < best) best = y, any = true;
                }
                long long mid = lo + (hi - lo) / 2;
                int next = x <= mid ? left[node] : right[node];
                if (x <= mid) hi = mid; else lo = mid + 1;
                if (!next) break;
                node = next;
            }
            out.push_back(best);
        }
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Li Chao tree over integer x in [-10^6, 10^6], children created on demand.
const LO: i64 = -1_000_000;
const HI: i64 = 1_000_000;

fn at(f: (i64, i64), x: i64) -> i64 {
    f.0 * x + f.1
}

pub fn solve(ops: Vec<Vec<i64>>) -> Vec<i64> {
    let mut line: Vec<Option<(i64, i64)>> = vec![None];
    let mut left = vec![0usize];
    let mut right = vec![0usize];
    let mut out = Vec::new();
    for op in &ops {
        if op[0] == 0 {
            let mut f = (op[1], op[2]);
            let (mut node, mut lo, mut hi) = (0usize, LO, HI);
            loop {
                let mut g = match line[node] {
                    None => {
                        line[node] = Some(f);
                        break;
                    }
                    Some(g) => g,
                };
                let mid = lo + (hi - lo) / 2;
                if at(f, mid) < at(g, mid) {
                    line[node] = Some(f);
                    std::mem::swap(&mut f, &mut g);
                }
                if lo == hi {
                    break;
                }
                let go_left = at(f, lo) < at(g, lo);
                let go_right = !go_left && at(f, hi) < at(g, hi);
                if !go_left && !go_right {
                    break;
                }
                let existing = if go_left { left[node] } else { right[node] };
                let next = if existing != 0 {
                    existing
                } else {
                    line.push(None);
                    left.push(0);
                    right.push(0);
                    let id = line.len() - 1;
                    if go_left {
                        left[node] = id;
                    } else {
                        right[node] = id;
                    }
                    id
                };
                if go_left {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
                node = next;
            }
        } else {
            let x = op[1];
            let (mut node, mut lo, mut hi) = (0usize, LO, HI);
            let mut best = i64::MAX;
            loop {
                if let Some(g) = line[node] {
                    best = best.min(at(g, x));
                }
                let mid = lo + (hi - lo) / 2;
                let next = if x <= mid {
                    hi = mid;
                    left[node]
                } else {
                    lo = mid + 1;
                    right[node]
                };
                if next == 0 {
                    break;
                }
                node = next;
            }
            out.push(best);
        }
    }
    out
}
```

</details>

#### What it costs
`O(log C)` per insert and per query with `C = 2·10^6 + 1` (about 21 levels), `O(n)` memory. Offline, sorting the
queries and building the hull once costs `O(n log n)` too. Li Chao trees also take line segments (insert into
`O(log C)` nodes, `O(log² C)` each).

#### Pitfalls
- Keeping every line in every node: the tree degenerates to scanning all lines.
- Sending the losing line into both children: it can win on one side only.
- Midpoints of negative ranges with truncating division in C++ (`(lo + hi) / 2` rounds toward zero): use `lo + (hi − lo) / 2`.
- 32-bit arithmetic: `k·x` reaches 10¹², plus `m` up to 10¹².
