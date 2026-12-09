#### The idea
**Consistent hashing** (Karger et al., 1997) underlies Dynamo, Cassandra, memcached clients and many cache and shard
routers. Variants: **rendezvous** (highest-random-weight) hashing picks `argmax_u hash(u, x)`, no ring at all, `O(n)`
per lookup; **jump consistent hash** maps to `0..n−1` in `O(log n)` with no memory but only supports adding/removing
the last bucket; **bounded loads** caps each node at `(1 + ε)` times the average.

```mermaid
flowchart LR
  K["key: mix64(x)"] --> S["successor on the ring"]
  S --> N["owner node"]
```

#### A solution
```python
MASK = (1 << 64) - 1


def mix64(x):
    """splitmix64's finaliser: a fixed 64-bit hash of a non-negative integer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)
import bisect


def solve(ops, v):
    ring = []                                  # sorted (position, node)
    out = []
    for op in ops:
        if op[0] == 0:
            for j in range(v):
                bisect.insort(ring, (mix64(op[1] * 1024 + j), op[1]))
        elif op[0] == 1:
            for j in range(v):
                point = (mix64(op[1] * 1024 + j), op[1])
                del ring[bisect.bisect_left(ring, point)]
        else:
            if not ring:
                out.append(-1)
                continue
            i = bisect.bisect_left(ring, (mix64(op[1]), -1))   # first point at or after the key
            out.append(ring[i % len(ring)][1])                 # wrap around the ring
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <cstdint>
#include <map>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<long long> solve(vector<vector<long long>>& ops, int v) {
    map<uint64_t, long long> ring;
    vector<long long> out;
    for (auto& op : ops) {
        uint64_t u = (uint64_t)op[1];
        if (op[0] == 0) {
            for (int j = 0; j < v; ++j) ring[mix64(u * 1024 + j)] = op[1];
        } else if (op[0] == 1) {
            for (int j = 0; j < v; ++j) ring.erase(mix64(u * 1024 + j));
        } else if (ring.empty()) {
            out.push_back(-1);
        } else {
            auto it = ring.lower_bound(mix64(u));
            if (it == ring.end()) it = ring.begin();
            out.push_back(it->second);
        }
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::BTreeMap;

fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(ops: Vec<Vec<u64>>, v: u64) -> Vec<i64> {
    let mut ring: BTreeMap<u64, i64> = BTreeMap::new();
    let mut out = Vec::new();
    for op in &ops {
        let u = op[1];
        match op[0] {
            0 => {
                for j in 0..v {
                    ring.insert(mix64(u * 1024 + j), u as i64);
                }
            }
            1 => {
                for j in 0..v {
                    ring.remove(&mix64(u * 1024 + j));
                }
            }
            _ => {
                let owner = ring.range(mix64(u)..).next().or_else(|| ring.iter().next()).map(|(_, &n)| n);
                out.push(owner.unwrap_or(-1));
            }
        }
    }
    out
}
```

</details>

#### What it costs
With a balanced tree: `O(v log(nv))` per add or remove, `O(log(nv))` per lookup. The Python list with `insort` pays
`O(nv)` memory moves per insert, fast in practice at these sizes.

#### Pitfalls
- Comparing positions as signed 64-bit numbers: half the ring sorts in the wrong place. Use `uint64_t` / `u64`.
- Forgetting the wrap-around: a key past the last point belongs to the first point.
- Ties broken by the key instead of by position: the successor is the first point with position `≥` the key's hash.
