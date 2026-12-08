#### The idea
This is a **shortest path in a DAG** whose topological order is simply row order, so one pass computes every
distance; no priority queue needed. The parents table turns distances into the path. Picking the cheapest next pixel
greedily from the top can walk into an expensive region that a slightly costlier first step would avoid.

```mermaid
flowchart TB
    A["dist[r-1][c-1]"] --> D["dist[r][c] = energy[r][c] + min(above three)"]
    B["dist[r-1][c]"] --> D
    C["dist[r-1][c+1]"] --> D
```

#### A solution
```python
def solve(energy):
    rows, cols = len(energy), len(energy[0])
    dist = list(energy[0])
    parent = []
    for r in range(1, rows):
        row = energy[r]
        new, came = [0] * cols, [0] * cols
        for c in range(cols):
            p = c
            if c > 0 and dist[c - 1] < dist[p]:
                p = c - 1
            if c + 1 < cols and dist[c + 1] < dist[p]:
                p = c + 1
            new[c] = row[c] + dist[p]
            came[c] = p
        dist = new
        parent.append(came)
    c = min(range(cols), key=dist.__getitem__)
    seam = [c]
    for came in reversed(parent):
        c = came[c]
        seam.append(c)
    return seam[::-1]
```

#### What it costs
`O(rows · cols)` time; `O(cols)` for the distances plus `O(rows · cols)` for the parents. Shrinking by `k` columns
repeats this `k` times, recomputing energy near the removed seam.

#### Pitfalls
- Walking greedily from the top: the cheap first pixel can lead to an expensive bottom.
- Reading `dist[c − 1]` or `dist[c + 1]` past the grid edge.
- Overwriting the distance row in place, so a pixel reads a neighbour's new value instead of the row above.
