#### The idea
The longest path in a DAG, computed in topological order. Kahn's algorithm produces that order and detects cycles for free. The finish time of each op is a one-line recurrence over its dependencies, and remembering which dependency won lets you walk the critical path back.

#### A solution
```python
from collections import deque


def solve(ops):
    duration = {name: d for name, d, _ in ops}
    deps = {name: list(ds) for name, _, ds in ops}
    users = {name: [] for name in duration}
    waiting = {}
    for name, ds in deps.items():
        for d in ds:
            if d not in duration:
                return [-1, []]
            users[d].append(name)
        waiting[name] = len(ds)
    ready = deque(name for name in duration if waiting[name] == 0)
    finish, via = {}, {}
    while ready:
        name = ready.popleft()
        start = max((finish[d] for d in deps[name]), default=0)
        via[name] = min((d for d in deps[name] if finish[d] == start), default=None)
        finish[name] = start + duration[name]
        for u in users[name]:
            waiting[u] -= 1
            if waiting[u] == 0:
                ready.append(u)
    if len(finish) < len(duration):
        return [-1, []]                       # the ops left over sit on a cycle
    if not finish:
        return [0, []]
    makespan = max(finish.values())
    node = min(n for n in finish if finish[n] == makespan)
    path = []
    while node is not None:
        path.append(node)
        node = via[node]
    return [makespan, path[::-1]]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <deque>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Topological order (Kahn) over op indices; each op starts when its latest dependency finishes.
// `via` remembers which dependency set the start (the smallest name on ties), to walk the path back.
pair<long long, vector<string>> solve(vector<tuple<string, int, vector<string>>>& ops) {
    int n = ops.size();
    unordered_map<string, int> id;
    for (int i = 0; i < n; ++i) id[get<0>(ops[i])] = i;
    vector<vector<int>> deps(n), users(n);
    vector<int> waiting(n);
    for (int i = 0; i < n; ++i) {
        for (auto& d : get<2>(ops[i])) {
            auto it = id.find(d);
            if (it == id.end()) return {-1, {}};
            deps[i].push_back(it->second);
            users[it->second].push_back(i);
        }
        waiting[i] = deps[i].size();
    }
    deque<int> ready;
    for (int i = 0; i < n; ++i)
        if (waiting[i] == 0) ready.push_back(i);
    vector<long long> finish(n, 0);
    vector<int> via(n, -1);
    int done = 0;
    while (!ready.empty()) {
        int op = ready.front();
        ready.pop_front();
        ++done;
        long long start = 0;
        for (int d : deps[op]) start = max(start, finish[d]);
        for (int d : deps[op])
            if (finish[d] == start && (via[op] == -1 || get<0>(ops[d]) < get<0>(ops[via[op]]))) via[op] = d;
        finish[op] = start + get<1>(ops[op]);
        for (int u : users[op])
            if (--waiting[u] == 0) ready.push_back(u);
    }
    if (done < n) return {-1, {}};
    if (n == 0) return {0, {}};
    long long makespan = *max_element(finish.begin(), finish.end());
    int node = -1;
    for (int i = 0; i < n; ++i)
        if (finish[i] == makespan && (node == -1 || get<0>(ops[i]) < get<0>(ops[node]))) node = i;
    vector<string> path;
    for (; node != -1; node = via[node]) path.push_back(get<0>(ops[node]));
    reverse(path.begin(), path.end());
    return {makespan, path};
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::{HashMap, VecDeque};

// Topological order (Kahn) over op indices; each op starts when its latest dependency finishes.
// `via` remembers which dependency set the start (the smallest name on ties), to walk the path back.
pub fn solve(ops: Vec<(String, i64, Vec<String>)>) -> (i64, Vec<String>) {
    let n = ops.len();
    let id: HashMap<&str, usize> = ops.iter().enumerate().map(|(i, op)| (op.0.as_str(), i)).collect();
    let mut deps = vec![Vec::new(); n];
    let mut users = vec![Vec::new(); n];
    for (i, op) in ops.iter().enumerate() {
        for d in &op.2 {
            match id.get(d.as_str()) {
                Some(&j) => {
                    deps[i].push(j);
                    users[j].push(i);
                }
                None => return (-1, vec![]),
            }
        }
    }
    let mut waiting: Vec<usize> = deps.iter().map(|d| d.len()).collect();
    let mut ready: VecDeque<usize> = (0..n).filter(|&i| waiting[i] == 0).collect();
    let mut finish = vec![0i64; n];
    let mut via: Vec<Option<usize>> = vec![None; n];
    let mut done = 0;
    while let Some(op) = ready.pop_front() {
        done += 1;
        let start = deps[op].iter().map(|&d| finish[d]).max().unwrap_or(0);
        via[op] = deps[op].iter().copied().filter(|&d| finish[d] == start).min_by(|&a, &b| ops[a].0.cmp(&ops[b].0));
        finish[op] = start + ops[op].1;
        for &u in &users[op] {
            waiting[u] -= 1;
            if waiting[u] == 0 {
                ready.push_back(u);
            }
        }
    }
    if done < n {
        return (-1, vec![]);
    }
    if n == 0 {
        return (0, vec![]);
    }
    let makespan = *finish.iter().max().unwrap();
    let mut node = (0..n).filter(|&i| finish[i] == makespan).min_by(|&a, &b| ops[a].0.cmp(&ops[b].0));
    let mut path = Vec::new();
    while let Some(i) = node {
        path.push(ops[i].0.clone());
        node = via[i];
    }
    path.reverse();
    (makespan, path)
}
```

</details>

#### What it costs
`O(V + E)` time and memory, where `E` is the total number of dependencies. The same computation sits inside build systems, task schedulers and project-planning tools, and inside ML compilers and frameworks that schedule a graph of kernels across streams. The critical path is what bounds a step's time no matter how many workers you add, so it is where an optimization pays off: shortening an op that isn't on it changes nothing.

#### Pitfalls
- Recursion without memoization: it re-walks shared subgraphs exponentially often, and deep graphs overflow Python's recursion limit.
- Missing the cycle check: the ops on a cycle never enter the queue, so they silently get no finish time.
- Following the dependency with the longest **duration** instead of the latest **finish**.
