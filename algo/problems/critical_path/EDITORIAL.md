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

#### What it costs
`O(V + E)` time and memory, where `E` is the total number of dependencies. The same computation sits inside build systems, task schedulers and project-planning tools, and inside ML compilers and frameworks that schedule a graph of kernels across streams. The critical path is what bounds a step's time no matter how many workers you add, so it is where an optimization pays off: shortening an op that isn't on it changes nothing.

#### Pitfalls
- Recursion without memoization: it re-walks shared subgraphs exponentially often, and deep graphs overflow Python's recursion limit.
- Missing the cycle check: the ops on a cycle never enter the queue, so they silently get no finish time.
- Following the dependency with the longest **duration** instead of the latest **finish**.
