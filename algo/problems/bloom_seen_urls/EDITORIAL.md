#### The idea
A **Bloom filter** answers "have I seen `x`?" with one-sided error in `m` bits regardless of how big each `x` is.
Insert sets `k` bits; query checks them. The false-positive rate after `n` inserts is about `(1 − e^(−kn/m))^k`,
minimised at `k = (m/n)·ln 2`.

| bits per item `m/n` | best `k` | false positives |
| ------------------- | -------- | --------------- |
| 8                   | 6        | ≈ 2 %           |
| 10                  | 7        | ≈ 0.8 %         |
| 16                  | 11       | ≈ 0.05 %        |

**Double hashing** (Kirsch and Mitzenmacher) builds the `k` positions as `h1 + j·h2`, so only two hashes are computed
per item.

#### A solution
```python
MASK = (1 << 64) - 1


def mix64(x):
    """splitmix64's finaliser: a fixed 64-bit hash of a non-negative integer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def solve(urls, m, k):
    bits = bytearray(m)
    dropped = []
    for i, url in enumerate(urls):
        h1 = mix64(url)
        h2 = mix64(h1)
        # double hashing: k bit positions from two hashes
        pos = [((h1 + j * h2) & MASK) % m for j in range(k)]
        if all(bits[p] for p in pos):
            dropped.append(i)              # "maybe seen": the crawler skips it
        else:
            for p in pos:
                bits[p] = 1
    return dropped
```

<details><summary>The same in C++</summary>

```cpp
#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<int> solve(vector<long long>& urls, long long m, int k) {
    vector<uint8_t> bits(m, 0);
    vector<uint64_t> pos(k);
    vector<int> dropped;
    for (size_t i = 0; i < urls.size(); ++i) {
        uint64_t h1 = mix64((uint64_t)urls[i]), h2 = mix64(h1);
        bool seen = true;
        for (int j = 0; j < k; ++j) {
            pos[j] = (h1 + (uint64_t)j * h2) % (uint64_t)m;
            if (!bits[pos[j]]) seen = false;
        }
        if (seen) dropped.push_back((int)i);
        else for (int j = 0; j < k; ++j) bits[pos[j]] = 1;
    }
    return dropped;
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

pub fn solve(urls: Vec<u64>, m: u64, k: usize) -> Vec<usize> {
    let mut bits = vec![false; m as usize];
    let mut pos = vec![0usize; k];
    let mut dropped = Vec::new();
    for (i, &url) in urls.iter().enumerate() {
        let h1 = mix64(url);
        let h2 = mix64(h1);
        let mut seen = true;
        for j in 0..k {
            pos[j] = (h1.wrapping_add((j as u64).wrapping_mul(h2)) % m) as usize;
            if !bits[pos[j]] {
                seen = false;
            }
        }
        if seen {
            dropped.push(i);
        } else {
            for &p in &pos {
                bits[p] = true;
            }
        }
    }
    dropped
}
```

</details>

#### What it costs
`O(n·k)` time and `m` bits of memory (a byte per bit in the Python solution for simplicity). Deletion is not
supported; a **counting** Bloom filter (small counters instead of bits) or a cuckoo filter adds it.

#### Pitfalls
- Setting bits before checking them: then every url looks seen.
- Forgetting the mod 2⁶⁴ wrap before mod m: Python integers do not overflow, so the positions differ from C++ and Rust.
- Using `h2 = 0` positions: here `h2 = mix64(h1)` is fixed by the statement; in your own filters force `h2` odd so the positions differ.
