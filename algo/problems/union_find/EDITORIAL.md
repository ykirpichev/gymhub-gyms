#### The idea
Each group is a tree; its root names the group. `find` walks to the root, `union` hangs one root under the other. Two
small rules keep the trees almost flat:

- **Union by size:** hang the smaller tree under the larger, so a node's depth grows only when its tree at least
  doubles. Depth stays `O(log n)`.
- **Path compression:** after a `find`, point the nodes on the path closer to the root. The version below uses path
  halving (each node skips to its grandparent), which needs no recursion and no second pass.

```mermaid
flowchart BT
    a["4"] --> b["2"]
    b --> c["0 (root)"]
    d["3"] --> c
    e["1"] --> c
```

After `find(4)` with path halving, `4` points to `0` directly.

#### A solution
```python
def solve(n, ops):
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    answers = []
    for op, a, b in ops:
        ra, rb = find(a), find(b)
        if op == "same":
            answers.append(ra == rb)
        elif ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra               # smaller tree under the larger
            size[ra] += size[rb]
    return answers
```

<details><summary>The same in C++</summary>

```cpp
#include <numeric>
#include <utility>
#include <vector>
using namespace std;

struct Op {
    bool is_union;
    int a, b;
};

vector<bool> solve(int n, vector<Op>& ops) {
    vector<int> parent(n), size(n, 1);
    iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];  // path halving
            x = parent[x];
        }
        return x;
    };
    vector<bool> answers;
    for (const Op& op : ops) {
        int ra = find(op.a), rb = find(op.b);
        if (!op.is_union) {
            answers.push_back(ra == rb);
        } else if (ra != rb) {
            if (size[ra] < size[rb]) swap(ra, rb);
            parent[rb] = ra;
            size[ra] += size[rb];
        }
    }
    return answers;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub enum Op {
    Union(usize, usize),
    Same(usize, usize),
}

fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]]; // path halving
        x = parent[x];
    }
    x
}

// Union by size with path halving: near-constant time per operation.
pub fn solve(n: usize, ops: Vec<Op>) -> Vec<bool> {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut answers = Vec::new();
    for op in ops {
        match op {
            Op::Same(a, b) => answers.push(find(&mut parent, a) == find(&mut parent, b)),
            Op::Union(a, b) => {
                let (mut ra, mut rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    if size[ra] < size[rb] {
                        std::mem::swap(&mut ra, &mut rb);
                    }
                    parent[rb] = ra;
                    size[ra] += size[rb];
                }
            }
        }
    }
    answers
}
```

</details>

#### What it costs
With both rules, `m` operations take `O(m·α(n))`, where `α` is the inverse Ackermann function, at most 4 for any `n`
you will meet. Without either rule, the benchmark's chain of unions makes each `find` `O(n)`: about `3·10¹⁰` steps.
Union-find is the engine of Kruskal's minimum spanning tree, connected components in a stream, and percolation.

#### Pitfalls
- A recursive `find` in Python on a deep tree: `RecursionError` before compression has a chance to help.
- Linking `parent[a] = b` instead of linking the **roots**.
- Union by size without updating the size of the new root.
