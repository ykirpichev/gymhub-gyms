#### The idea
The **count-min sketch** (Cormode and Muthukrishnan, 2005) is a `d × w` grid of counters with one hash per row.
Updates touch one counter per row; queries take the minimum. It is linear (two sketches with the same hashes add up),
so shards can be merged, and with a heap of candidates it finds heavy hitters too.

```mermaid
flowchart LR
  X["item x"] --> R0["row 0: col h0(x)"]
  X --> R1["row 1: col h1(x)"]
  X --> R2["row 2: col h2(x)"]
  R0 --> M["estimate = min"]
  R1 --> M
  R2 --> M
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


def solve(ops, d, w, conservative):
    table = [[0] * w for _ in range(d)]
    out = []
    for op in ops:
        h = mix64(op[1])
        cols = [mix64((h + r) & MASK) % w for r in range(d)]          # one column per row
        estimate = min(table[r][cols[r]] for r in range(d))
        if op[0] == 1:
            out.append(estimate)
            continue
        c = op[2]
        if conservative:
            target = estimate + c                                # raise only counters below the new estimate
            for r in range(d):
                if table[r][cols[r]] < target:
                    table[r][cols[r]] = target
        else:
            for r in range(d):
                table[r][cols[r]] += c
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<long long> solve(vector<vector<long long>>& ops, int d, int w, int conservative) {
    vector<vector<long long>> table(d, vector<long long>(w, 0));
    vector<size_t> col(d);
    vector<long long> out;
    for (auto& op : ops) {
        uint64_t h = mix64((uint64_t)op[1]);
        long long est = -1;
        for (int r = 0; r < d; ++r) {
            col[r] = mix64(h + (uint64_t)r) % (uint64_t)w;
            long long v = table[r][col[r]];
            if (est < 0 || v < est) est = v;
        }
        if (op[0] == 1) { out.push_back(est); continue; }
        for (int r = 0; r < d; ++r) {
            long long& cell = table[r][col[r]];
            if (conservative) cell = max(cell, est + op[2]);
            else cell += op[2];
        }
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(ops: Vec<Vec<u64>>, d: usize, w: usize, conservative: i64) -> Vec<u64> {
    let mut table = vec![vec![0u64; w]; d];
    let mut col = vec![0usize; d];
    let mut out = Vec::new();
    for op in &ops {
        let h = mix64(op[1]);
        let mut est = u64::MAX;
        for r in 0..d {
            col[r] = (mix64(h.wrapping_add(r as u64)) % w as u64) as usize;
            est = est.min(table[r][col[r]]);
        }
        if op[0] == 1 {
            out.push(est);
            continue;
        }
        for r in 0..d {
            let cell = &mut table[r][col[r]];
            if conservative == 1 {
                *cell = (*cell).max(est + op[2]);
            } else {
                *cell += op[2];
            }
        }
    }
    out
}
```

</details>

#### What it costs
`O(d)` per op and `d·w` counters. The conservative update gives up linearity (two conservative sketches cannot be
merged exactly) in exchange for smaller errors.

#### Pitfalls
- Taking the average or the median of the rows: that is the count sketch's estimator (with ± signs), not count-min's.
- Conservative update computed from counters already raised in this same op: compute the estimate first.
- Overflow: counts reach 1.5·10⁸, fine in 64 bits.
