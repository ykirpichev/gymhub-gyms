#### The idea
**Rolling hashes** turn substring equality into number equality. With a random base `B` and a prime `M`, two different
strings of length `L` have the same hash with probability at most `L / M` (they would have to be roots of a nonzero
polynomial of degree `< L`). With `M = 2^61 − 1` and `n · q · log n` comparisons that is far below one in a million.
A fixed base with a small modulus, on the other hand, can be broken on purpose, which is why random bases matter.

```mermaid
flowchart LR
    A["prefix hashes h[i], powers B^i"] --> B["hash of any span in O(1)"]
    B --> C["binary search L: spans of length L equal?"]
    C --> D["answer = largest such L"]
```

#### A solution
```python
import random

MOD = (1 << 61) - 1


def solve(text, queries):
    base = random.randrange(10**5, MOD - 1)        # random base: no fixed input can force a collision
    n = len(text)
    h = [0] * (n + 1)
    pw = [1] * (n + 1)
    for i, c in enumerate(text):
        h[i + 1] = (h[i] * base + ord(c)) % MOD
        pw[i + 1] = pw[i] * base % MOD

    def same(a, b, length):                         # text[a:a+length] == text[b:b+length], by hash
        return (h[a + length] - h[a] * pw[length]) % MOD == (h[b + length] - h[b] * pw[length]) % MOD

    out = []
    for a, b in queries:
        lo, hi = 0, n - max(a, b)                   # the answer lies in [lo, hi]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if same(a, b, mid):
                lo = mid
            else:
                hi = mid - 1
        out.append(lo)
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <chrono>
#include <random>
#include <string>
#include <vector>
using namespace std;

// Rolling hash modulo 2^61 - 1 with a random base; binary search the common-prefix length per query.
typedef unsigned long long u64;
static const u64 MOD = (1ULL << 61) - 1;

static u64 mul(u64 a, u64 b) {
    __uint128_t c = (__uint128_t)a * b;
    u64 r = (u64)(c & MOD) + (u64)(c >> 61);
    return r >= MOD ? r - MOD : r;
}

vector<int> solve(string& text, vector<vector<int>>& queries) {
    int n = text.size();
    mt19937_64 rng(chrono::steady_clock::now().time_since_epoch().count());
    u64 base = rng() % (MOD - 100000) + 100000;
    vector<u64> h(n + 1, 0), pw(n + 1, 1);
    for (int i = 0; i < n; ++i) {
        h[i + 1] = (mul(h[i], base) + (unsigned char)text[i]) % MOD;
        pw[i + 1] = mul(pw[i], base);
    }
    auto span = [&](int i, int len) { return (h[i + len] + MOD - mul(h[i], pw[len])) % MOD; };
    vector<int> out;
    for (auto& q : queries) {
        int a = q[0], b = q[1], lo = 0, hi = n - max(a, b);
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (span(a, mid) == span(b, mid)) lo = mid;
            else hi = mid - 1;
        }
        out.push_back(lo);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::time::{SystemTime, UNIX_EPOCH};

// Rolling hash modulo 2^61 - 1 with a random base; binary search the common-prefix length per query.
const MOD: u64 = (1 << 61) - 1;

fn mul(a: u64, b: u64) -> u64 {
    let c = a as u128 * b as u128;
    let r = (c & MOD as u128) as u64 + (c >> 61) as u64;
    if r >= MOD {
        r - MOD
    } else {
        r
    }
}

pub fn solve(text: String, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let t = text.as_bytes();
    let n = t.len();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
    let base = (nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15) % (MOD - 100_000)) + 100_000;
    let mut h = vec![0u64; n + 1];
    let mut pw = vec![1u64; n + 1];
    for i in 0..n {
        h[i + 1] = (mul(h[i], base) + t[i] as u64) % MOD;
        pw[i + 1] = mul(pw[i], base);
    }
    let span = |i: usize, len: usize| (h[i + len] + MOD - mul(h[i], pw[len])) % MOD;
    queries
        .iter()
        .map(|&(a, b)| {
            let (mut lo, mut hi) = (0, n - a.max(b));
            while lo < hi {
                let mid = (lo + hi + 1) / 2;
                if span(a, mid) == span(b, mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        })
        .collect()
}
```

</details>

#### What it costs
`O(n)` to build and `O(log n)` per query. A suffix array with an LCP array and a range-minimum structure answers each
query in `O(1)` exactly, at a higher build cost (see the string indexes deep dive). In C++ and Rust, multiply
modulo `2^61 − 1` with a 128-bit product.

#### Pitfalls
- A small modulus (say `10^9 + 7`) with many comparisons: collisions become likely. Use `2^61 − 1` or two moduli.
- A fixed, guessable base on adversarial input.
- Binary searching past the end of the shorter suffix.
- Overflowing the multiplication in C++ or Rust: use a 128-bit product.
