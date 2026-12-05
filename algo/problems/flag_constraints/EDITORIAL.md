#### The idea
A rule `a ∨ b` is equivalent to the pair of implications `¬a → b` and `¬b → a`. Put all `2n` conditions in a
directed **implication graph** with those edges. A path `x ⇝ y` means "choosing `x` forces `y`".

- If some flag has `x ⇝ ¬x` **and** `¬x ⇝ x`, both sides force their opposite: unsatisfiable. In SCC terms: `x` and
  `¬x` share a component.
- Otherwise, take the components in topological order of the condensation, and for each flag pick the side whose
  component comes **later**. Implications only flow downstream, so a chosen condition can never force the opposite of
  something already chosen. (The graph is *skew-symmetric*: `x ⇝ y` iff `¬y ⇝ ¬x`, which is what makes this greedy
  choice consistent.)

```mermaid
flowchart LR
  n1["¬1"] --> p2["2"]
  n2["¬2"] --> p1["1"]
  p1 --> p3["3"]
  n3["¬3"] --> n1
  p2 --> n3
  p3 --> n2
  p1 --> n2
  p2 --> n1
```

The graph above is the example. `1 → 3 → ¬2 → 1` is a cycle, and so is `2 → ¬3 → ¬1 → 2`, but no component holds a
flag together with its opposite, so a setting exists. No edge joins the two components, so either order is
topological. Putting `{2, ¬3, ¬1}` first, the later component `{1, 3, ¬2}` gives `1 = on, 3 = on, 2 = off`; the other
order gives the mirror answer `1 = off, 2 = on, 3 = off`, which is just as valid.

#### A solution
```python
def solve(n, clauses):
    N = 2 * n                                   # node 2i: flag i+1 on; node 2i+1: flag i+1 off

    def node(lit):
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    adj = [[] for _ in range(N)]
    for a, b in clauses:
        x, y = node(a), node(b)
        adj[x ^ 1].append(y)                    # not a -> b
        adj[y ^ 1].append(x)                    # not b -> a

    index = [-1] * N
    low = [0] * N
    comp = [-1] * N
    pos = [0] * N
    on_stack = [False] * N
    stack, counter, ncomp = [], 0, 0
    for start in range(N):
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
                if index[v] == -1:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    frames.append(v)
                elif on_stack[v] and index[v] < low[u]:
                    low[u] = index[v]
            else:
                frames.pop()
                if frames and low[u] < low[frames[-1]]:
                    low[frames[-1]] = low[u]
                if low[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = ncomp                 # Tarjan numbers components sinks first
                        if w == u:
                            break
                    ncomp += 1

    result = []
    for i in range(n):
        if comp[2 * i] == comp[2 * i + 1]:
            return []
        result.append(comp[2 * i] < comp[2 * i + 1])   # "on" is further downstream
    return result
```

#### What it costs
`O(n + m)` for `n` flags and `m` rules: the graph has `2n` nodes and `2m` edges, and one SCC pass does the rest. With
three conditions per rule (3-SAT) the problem is NP-complete; two is the boundary where implications are enough.

2-SAT hides in many places: placing two replicas so that conflicting ones never share a rack, choosing one of two
orientations for each label on a map, or deciding which of two slots each job takes when some pairs clash.

#### Pitfalls
- Adding only `¬a → b` and forgetting the contrapositive `¬b → a`. The graph must be skew-symmetric.
- Picking the side with the **larger** Tarjan number: that is the upstream side, and it can force a contradiction.
  (With Kosaraju the numbering is the other way round, because it emits components in topological order.)
- A recursive DFS on 200,000 nodes overflows Python's stack.
- Returning `None` or a partial list for unsatisfiable input: the answer is exactly `[]`.
