#### The idea
**HyperLogLog** (Flajolet, Fusy, Gandouet and Meunier, 2007) is the standard distinct-count sketch: Redis `PFCOUNT`,
BigQuery `APPROX_COUNT_DISTINCT`, Presto/Trino `approx_distinct`. Two sketches with the same `p` merge by taking the
register-wise maximum, so daily sketches roll up into weekly ones without touching raw data.

```mermaid
flowchart LR
  X["id"] --> H["64-bit hash"]
  H --> I["top p bits: register"]
  H --> Z["rest: count leading zeros + 1"]
  I --> M["M[idx] = max(M[idx], ρ)"]
  Z --> M
  M --> E["harmonic mean of 2^M -> estimate"]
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
import math


def solve(items, p, checkpoints):
    m = 1 << p
    alpha = 0.7213 / (1 + 1.079 / m)
    registers = [0] * m
    harmonic, zeros = float(m), m          # running sum of 2^-register, and empty registers
    out, ci = [], 0
    for i, x in enumerate(items):
        h = mix64(x)
        idx = h >> (64 - p)                # the first p bits pick a register
        rest = (h << p) & MASK
        rho = min(64 - rest.bit_length(), 64 - p) + 1   # position of the first 1 in the remaining bits
        if rho > registers[idx]:
            if registers[idx] == 0:
                zeros -= 1
            harmonic += 2.0 ** -rho - 2.0 ** -registers[idx]
            registers[idx] = rho
        while ci < len(checkpoints) and checkpoints[ci] == i:
            raw = alpha * m * m / harmonic
            out.append(m * math.log(m / zeros) if raw <= 2.5 * m and zeros > 0 else raw)
            ci += 1
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<double> solve(vector<long long>& items, int p, vector<int>& checkpoints) {
    int m = 1 << p;
    double alpha = 0.7213 / (1 + 1.079 / m);
    vector<int> reg(m, 0);
    double harmonic = m;
    int zeros = m;
    size_t ci = 0;
    vector<double> out;
    for (size_t i = 0; i < items.size(); ++i) {
        uint64_t h = mix64((uint64_t)items[i]);
        uint64_t idx = h >> (64 - p), rest = h << p;
        int lz = rest == 0 ? 64 : __builtin_clzll(rest);
        int rho = (lz < 64 - p ? lz : 64 - p) + 1;
        if (rho > reg[idx]) {
            if (reg[idx] == 0) --zeros;
            harmonic += ldexp(1.0, -rho) - ldexp(1.0, -reg[idx]);
            reg[idx] = rho;
        }
        while (ci < checkpoints.size() && checkpoints[ci] == (int)i) {
            double raw = alpha * m * m / harmonic;
            out.push_back(raw <= 2.5 * m && zeros > 0 ? m * log((double)m / zeros) : raw);
            ++ci;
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

pub fn solve(items: Vec<u64>, p: u32, checkpoints: Vec<usize>) -> Vec<f64> {
    let m = 1usize << p;
    let mf = m as f64;
    let alpha = 0.7213 / (1.0 + 1.079 / mf);
    let mut reg = vec![0i32; m];
    let mut harmonic = mf;
    let mut zeros = m;
    let mut ci = 0;
    let mut out = Vec::new();
    for (i, &x) in items.iter().enumerate() {
        let h = mix64(x);
        let idx = (h >> (64 - p)) as usize;
        let rest = h << p;
        let rho = rest.leading_zeros().min(64 - p) as i32 + 1;
        if rho > reg[idx] {
            if reg[idx] == 0 {
                zeros -= 1;
            }
            harmonic += 2f64.powi(-rho) - 2f64.powi(-reg[idx]);
            reg[idx] = rho;
        }
        while ci < checkpoints.len() && checkpoints[ci] == i {
            let raw = alpha * mf * mf / harmonic;
            out.push(if raw <= 2.5 * mf && zeros > 0 { mf * (mf / zeros as f64).ln() } else { raw });
            ci += 1;
        }
    }
    out
}
```

</details>

#### What it costs
`O(1)` per item, `O(1)` per checkpoint with the running sum, and `m` registers of 6 bits. HLL++ (Heule et al.) adds a
64-bit hash, bias correction for mid-range counts and a sparse representation for small ones.

#### Pitfalls
- `__builtin_clzll(0)` is undefined behaviour: handle `rest == 0` (ρ is then `64 − p + 1`).
- Taking the index from the low bits and ρ from the same bits: index and ρ must come from disjoint parts of the hash.
- An arithmetic mean of `2^M[j]`: a single large register then dominates the estimate.
