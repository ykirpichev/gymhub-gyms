#### The idea
**Branch and bound** on a balanced binary space partition. The tree has depth `O(log n)` and building it with median
splits costs `O(n log n)` (or `O(n log² n)` with a sort per level). For random points a query visits `O(log n)` nodes on
average; the worst case is `O(√n)` for a 2-d tree. The same pruning idea powers k-nearest-neighbour search in vector
databases, where many dimensions make it weaker and approximate indexes (HNSW, IVF) take over.

```mermaid
flowchart TB
    A["split x = 5"] --> B["split y = 3 (left half)"]
    A --> C["split y = 6 (right half)"]
    B --> D["..."]
    C --> E["..."]
```

#### A solution
```python
def solve(points, queries):
    order = list(range(len(points)))

    def build(ids, depth):                     # node: (index, axis, left, right)
        if not ids:
            return None
        axis = depth % 2
        ids.sort(key=lambda i: points[i][axis])
        mid = len(ids) // 2
        return (ids[mid], axis, build(ids[:mid], depth + 1), build(ids[mid + 1:], depth + 1))

    root = build(order, 0)
    answers = []
    for qx, qy in queries:
        best = [float("inf"), -1]              # squared distance, index
        q = (qx, qy)
        stack = [root]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            i, axis, left, right = node
            px, py = points[i]
            d = (px - qx) ** 2 + (py - qy) ** 2
            if d < best[0] or (d == best[0] and i < best[1]):
                best = [d, i]
            diff = q[axis] - points[i][axis]
            near, far = (left, right) if diff < 0 else (right, left)
            if diff * diff <= best[0]:
                stack.append(far)              # pushed first, so visited after the near side
            stack.append(near)
        answers.append(best[1])
    return answers
```

#### What it costs
`O(n log² n)` to build with a sort per level (`O(n log n)` with linear-time median selection, the quickselect
exercise), `O(n)` memory, and typically `O(log n)` per query.

#### Pitfalls
- Pruning with `<` instead of `<=`: a node at exactly the same distance with a smaller index can sit on the far side.
- Exploring the far side before the near one: still correct, but much less pruning.
- Using floating-point distances: compare squared integers.
