#### The idea
Contract every strongly connected component to a single node and what is left is a DAG: the **condensation**. In one
DFS, each component hangs off its first-discovered service (its *root*), and everything discovered after the root
that is still open belongs to the root's component or to a component nested deeper. Tarjan's algorithm keeps the open
services on a stack and recognizes a root at the moment it finishes:

- `index[u]`: when DFS first reached `u`.
- `low[u]`: the smallest `index` reachable from `u`'s subtree using tree edges and then **one** edge to a service still
  on the stack.
- `u` is a root exactly when `low[u] == index[u]`: nothing in its subtree climbs above it. Pop the stack down to `u`.

```mermaid
flowchart LR
  subgraph C1["component {0, 1, 2}"]
    n0((0)) --> n1((1)) --> n2((2)) --> n0
  end
  subgraph C2["component {3, 4}"]
    n3((3)) --> n4((4)) --> n3
  end
  n2 --> n3
  n5((5)) --> n4
```

Edges into a component that has already been popped (like `5 → 4` above, if 4 was finished first) are ignored: that
component is closed, and it cannot reach back.

#### A solution
```python
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    pos = [0] * n                    # next edge to try, per service: the explicit call stack's "program counter"
    stack, comps, counter = [], [], 0
    for start in range(n):
        if index[start] != -1:
            continue
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack[start] = True
        frames = [start]
        while frames:
            u = frames[-1]
            if pos[u] < len(adj[u]):
                v = adj[u][pos[u]]
                pos[u] += 1
                if index[v] == -1:                  # tree edge: descend
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    frames.append(v)
                elif on_stack[v] and index[v] < low[u]:
                    low[u] = index[v]               # edge back into the open part
            else:
                frames.pop()
                if frames and low[u] < low[frames[-1]]:
                    low[frames[-1]] = low[u]        # the "return" of the recursive version
                if low[u] == index[u]:              # u is a root: pop its component
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    comps.append(sorted(comp))
    comps.sort()
    return comps
```

#### What it costs
`O(n + m)` time and memory: every edge is looked at once. Sorting the output adds `O(n log n)`. Tarjan emits
components in **reverse topological order** of the condensation (sinks first), which is often exactly what the next
step wants: dependency resolution, 2-SAT, or DP over the condensation.

Kosaraju's algorithm is the alternative: DFS once to get finish order, then DFS the **reversed** graph in decreasing
finish order; each tree of the second pass is a component. It is easier to get right and needs the reversed graph.

#### Pitfalls
- Recursion: a cycle through 100,000 services is a DFS 100,000 deep. Python's default limit is 1,000, and raising it
  far enough crashes the interpreter instead.
- Using `low[v]` instead of `index[v]` for a back edge works for SCCs but is wrong in the bridges algorithm; learn the
  `index` version and use it everywhere.
- Lowering `low[u]` through an edge to a service whose component is already popped merges unrelated components. Check
  `on_stack`.
- Forgetting to start DFS from every unvisited service: the graph need not be connected.
