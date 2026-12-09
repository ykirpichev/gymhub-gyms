#### The idea
**Algorithm R** keeps exactly `k` items and touches each stream item once. The invariant "every item seen so far is in
the sample with probability `k / seen`" is preserved by admitting item `i` with probability `k / (i + 1)` into a
uniformly chosen slot.

```mermaid
flowchart LR
  S["item i arrives"] --> D{"j = rand mod (i+1) < k ?"}
  D -- yes --> R["replace slot j"]
  D -- no --> K["skip"]
```

Variants: **weighted** reservoir sampling (key `u^(1/w)` per item, keep the `k` largest), and **distributed**
sampling, where each shard keeps a reservoir and the merge samples from the shard reservoirs in proportion to their
stream lengths.

#### A solution
```python
MASK = (1 << 64) - 1


def mix64(x):
    """splitmix64's finaliser: a fixed 64-bit hash of a non-negative integer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def solve(items, k, seed):
    sample = []
    for i, item in enumerate(items):
        if i < k:
            sample.append(item)                # the first k fill the reservoir
        else:
            j = mix64(seed + i) % (i + 1)      # a uniform slot among the i + 1 seen so far
            if j < k:
                sample[j] = item               # kept with probability k / (i + 1)
    return sample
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

vector<int> solve(vector<int>& items, int k, long long seed) {
    vector<int> sample;
    for (size_t i = 0; i < items.size(); ++i) {
        if ((long long)i < k) {
            sample.push_back(items[i]);
        } else {
            uint64_t j = mix64((uint64_t)seed + i) % (uint64_t)(i + 1);
            if (j < (uint64_t)k) sample[j] = items[i];
        }
    }
    return sample;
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

pub fn solve(items: Vec<i64>, k: usize, seed: u64) -> Vec<i64> {
    let mut sample: Vec<i64> = Vec::with_capacity(k);
    for (i, &item) in items.iter().enumerate() {
        if i < k {
            sample.push(item);
        } else {
            let j = mix64(seed.wrapping_add(i as u64)) % (i as u64 + 1);
            if j < k as u64 {
                sample[j as usize] = item;
            }
        }
    }
    sample
}
```

</details>

#### What it costs
`O(n)` time and `O(k)` memory: one hash and one comparison per item. Algorithm L skips ahead geometrically and draws
only `O(k log(n/k))` random numbers, which matters when generating randomness is the expensive part.

#### Pitfalls
- `mix64(seed + i) % i` instead of `% (i + 1)`: item `i` must be able to land on its own position, or the sample is biased.
- Signed 64-bit arithmetic in C++ (overflow is undefined) or Rust (panics in debug): use `uint64_t` / `u64` with wrapping.
- Returning the sample sorted: the order of slots is part of the answer here.
