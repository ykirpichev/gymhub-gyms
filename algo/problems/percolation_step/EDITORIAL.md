#### The idea
**Union-find with virtual sites.** Cells are `r·n + c`; site `n²` is TOP and `n² + 1` is BOTTOM. Opening a cell unions
it with its open neighbours and, on the edge rows, with TOP or BOTTOM. The plate leaks the moment TOP and BOTTOM share
a root. This is the classic percolation model from statistical physics: on a large random grid, a leak appears once
about 59% of the cells are open.

```mermaid
flowchart LR
    T((TOP)) --- A["(0,1)"] --- B["(1,1)"] --- C["(2,1)"] --- D((BOTTOM))
```

#### A solution
```python
def solve(n, opens):
    top, bottom = n * n, n * n + 1
    parent = list(range(n * n + 2))
    size = [1] * (n * n + 2)
    is_open = [False] * (n * n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]

    for step, (r, c) in enumerate(opens, start=1):
        cell = r * n + c
        is_open[cell] = True
        if r == 0:
            union(cell, top)
        if r == n - 1:
            union(cell, bottom)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < n and 0 <= nc < n and is_open[nr * n + nc]:
                union(cell, nr * n + nc)
        if find(top) == find(bottom):
            return step
    return -1
```

<details><summary>The same in C++</summary>

```cpp
#include <numeric>
#include <utility>
#include <vector>
using namespace std;

// Union-find over the cells plus two virtual sites, TOP (n*n) and BOTTOM (n*n + 1).
int solve(int n, vector<vector<int>>& opens) {
    int top = n * n, bottom = n * n + 1;
    vector<int> parent(n * n + 2), size(n * n + 2, 1);
    iota(parent.begin(), parent.end(), 0);
    vector<char> is_open(n * n, 0);
    auto find = [&](int x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a), b = find(b);
        if (a == b) return;
        if (size[a] < size[b]) swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    };
    for (int step = 0; step < (int)opens.size(); ++step) {
        int r = opens[step][0], c = opens[step][1], cell = r * n + c;
        is_open[cell] = 1;
        if (r == 0) unite(cell, top);
        if (r == n - 1) unite(cell, bottom);
        if (r > 0 && is_open[cell - n]) unite(cell, cell - n);
        if (r < n - 1 && is_open[cell + n]) unite(cell, cell + n);
        if (c > 0 && is_open[cell - 1]) unite(cell, cell - 1);
        if (c < n - 1 && is_open[cell + 1]) unite(cell, cell + 1);
        if (find(top) == find(bottom)) return step + 1;
    }
    return -1;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn unite(parent: &mut Vec<usize>, size: &mut Vec<usize>, a: usize, b: usize) {
    let (mut a, mut b) = (find(parent, a), find(parent, b));
    if a == b {
        return;
    }
    if size[a] < size[b] {
        std::mem::swap(&mut a, &mut b);
    }
    parent[b] = a;
    size[a] += size[b];
}

// Union-find over the cells plus two virtual sites, TOP (n*n) and BOTTOM (n*n + 1).
pub fn solve(n: usize, opens: Vec<(usize, usize)>) -> i64 {
    let (top, bottom) = (n * n, n * n + 1);
    let mut parent: Vec<usize> = (0..n * n + 2).collect();
    let mut size = vec![1usize; n * n + 2];
    let mut is_open = vec![false; n * n];
    for (step, &(r, c)) in opens.iter().enumerate() {
        let cell = r * n + c;
        is_open[cell] = true;
        if r == 0 {
            unite(&mut parent, &mut size, cell, top);
        }
        if r == n - 1 {
            unite(&mut parent, &mut size, cell, bottom);
        }
        if r > 0 && is_open[cell - n] {
            unite(&mut parent, &mut size, cell, cell - n);
        }
        if r + 1 < n && is_open[cell + n] {
            unite(&mut parent, &mut size, cell, cell + n);
        }
        if c > 0 && is_open[cell - 1] {
            unite(&mut parent, &mut size, cell, cell - 1);
        }
        if c + 1 < n && is_open[cell + 1] {
            unite(&mut parent, &mut size, cell, cell + 1);
        }
        if find(&mut parent, top) == find(&mut parent, bottom) {
            return step as i64 + 1;
        }
    }
    -1
}
```

</details>

#### What it costs
`O(n² · α(n²))` over all steps: four unions per opened cell, each nearly constant. A BFS from the top row after every
step is `O(n⁴)`, hopeless for `n = 400`. A common follow-up is "which cells are full?" (connected to TOP): with a
single union-find, BOTTOM can wrongly make bottom cells look full through each other ("backwash"); a second
union-find without BOTTOM fixes it.

#### Pitfalls
- Checking a fresh BFS after every opened cell: correct, but `O(n⁴)`.
- Forgetting that `n = 1` leaks on the first step (the cell is in both the top and bottom row).
- Connecting diagonal neighbours.
- Returning a 0-based step.
