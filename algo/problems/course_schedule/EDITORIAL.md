#### The idea
Kahn's algorithm peels the graph from the sources inward. A course is **ready** when all its prerequisites are taken,
which is when its in-degree reaches 0. Taking a course removes its outgoing edges; any course whose in-degree drops to
0 becomes ready. With the ready set in a min-heap, every step takes the smallest ready label, which is the
lexicographically smallest order.

```mermaid
flowchart LR
    c0["0"] --> c1["1"]
    c0 --> c2["2"]
    c1 --> c3["3"]
    c2 --> c3
```

Ready `{0}` → take 0 → ready `{1, 2}` → take 1 → ready `{2}` → take 2 → ready `{3}` → take 3. A cycle shows up as
courses whose in-degree never reaches 0: the loop ends with fewer than `n` courses taken.

#### A solution
```python
import heapq


def solve(n, prerequisites):
    after = [[] for _ in range(n)]    # after[b]: courses that need b
    waiting = [0] * n                 # unfinished prerequisites per course
    for a, b in prerequisites:
        after[b].append(a)
        waiting[a] += 1
    ready = [c for c in range(n) if waiting[c] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        c = heapq.heappop(ready)
        order.append(c)
        for d in after[c]:
            waiting[d] -= 1
            if waiting[d] == 0:
                heapq.heappush(ready, d)
    return order if len(order) == n else []
```

<details><summary>The same in C++</summary>

```cpp
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Kahn's algorithm with a min-heap of ready courses, so ties go to the smallest number.
vector<int> solve(int n, vector<vector<int>>& prerequisites) {
    vector<vector<int>> after(n);
    vector<int> waiting(n, 0);
    for (auto& p : prerequisites) {
        after[p[1]].push_back(p[0]);
        ++waiting[p[0]];
    }
    priority_queue<int, vector<int>, greater<int>> ready;
    for (int c = 0; c < n; ++c)
        if (waiting[c] == 0) ready.push(c);
    vector<int> order;
    while (!ready.empty()) {
        int c = ready.top();
        ready.pop();
        order.push_back(c);
        for (int d : after[c])
            if (--waiting[d] == 0) ready.push(d);
    }
    if ((int)order.size() != n) order.clear();
    return order;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Kahn's algorithm with a min-heap of ready courses, so ties go to the smallest number.
pub fn solve(n: usize, prerequisites: Vec<(usize, usize)>) -> Vec<usize> {
    let mut after = vec![Vec::new(); n];
    let mut waiting = vec![0usize; n];
    for &(a, b) in &prerequisites {
        after[b].push(a);
        waiting[a] += 1;
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..n).filter(|&c| waiting[c] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(c)) = ready.pop() {
        order.push(c);
        for &d in &after[c] {
            waiting[d] -= 1;
            if waiting[d] == 0 {
                ready.push(Reverse(d));
            }
        }
    }
    if order.len() != n {
        order.clear();
    }
    order
}
```

</details>

#### What it costs
`O((n + m) log n)` with the heap; a plain queue makes it `O(n + m)` but returns some valid order rather than the
smallest. DFS with three colours (unvisited, on the stack, done) also detects cycles and gives a reverse postorder.
Build systems (make, Bazel), spreadsheet recalculation, and ML frameworks (scheduling ops in a compute graph, or
pipeline stages) all run a topological sort.

#### Pitfalls
- Reversing the edge direction: `[a, b]` means `b` comes **first**.
- Deduplicating repeated pairs in the adjacency list but not in the in-degree (or the reverse), which leaves a course
  waiting forever.
- Returning a partial order instead of `[]` when there is a cycle.
- Recursive DFS in Python on a 100,000-node chain: `RecursionError`.
