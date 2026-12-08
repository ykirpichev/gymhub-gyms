#### The idea
**FFT** is divide and conquer like Karatsuba, but with `a = 2, b = 2, d = 1` in the master method: `O(n log n)`.
Evaluating at `ω^k` and at `ω^(k + n/2) = −ω^k` shares the even and odd halves, which is the butterfly
`(u + ω^k v, u − ω^k v)`. Over the complex numbers rounding errors grow with size and value; modulo a prime with the
right roots of unity every step is exact, which is why competitive and cryptographic code uses NTT. For exact results
larger than the modulus, run two or three primes and combine with the Chinese remainder theorem.

```mermaid
flowchart LR
    A["a, b"] --> B["NTT(a), NTT(b)"]
    B --> C["multiply pointwise"]
    C --> D["inverse NTT"]
    D --> E["c = a * b"]
```

#### A solution
```python
MOD = 998244353          # 119 · 2^23 + 1: has 2^23-th roots of unity
ROOT = 3


def _transform(a, invert):
    n = len(a)
    j = 0
    for i in range(1, n):                 # bit-reversal permutation
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w = pow(ROOT, (MOD - 1) // length, MOD)
        if invert:
            w = pow(w, MOD - 2, MOD)
        half = length // 2
        powers = [1] * half
        for k in range(1, half):
            powers[k] = powers[k - 1] * w % MOD
        for start in range(0, n, length):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * powers[k] % MOD
                a[start + k] = (u + v) % MOD
                a[start + k + half] = (u - v) % MOD
        length <<= 1
    if invert:
        inv = pow(n, MOD - 2, MOD)
        for i in range(n):
            a[i] = a[i] * inv % MOD


def solve(a, b):
    need = len(a) + len(b) - 1
    size = 1
    while size < need:
        size <<= 1
    fa = a + [0] * (size - len(a))
    fb = b + [0] * (size - len(b))
    _transform(fa, False)
    _transform(fb, False)
    fc = [x * y % MOD for x, y in zip(fa, fb)]
    _transform(fc, True)
    return fc[:need]
```

<details><summary>The same in C++</summary>

```cpp
#include <utility>
#include <vector>
using namespace std;

// Number-theoretic transform modulo 998244353 (primitive root 3).
static const long long MOD = 998244353, ROOT = 3;

static long long power(long long base, long long e) {
    long long r = 1;
    base %= MOD;
    for (; e; e >>= 1, base = base * base % MOD)
        if (e & 1) r = r * base % MOD;
    return r;
}

static void transform(vector<long long>& a, bool invert) {
    int n = a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        long long w = power(ROOT, (MOD - 1) / len);
        if (invert) w = power(w, MOD - 2);
        int half = len / 2;
        vector<long long> pw(half, 1);
        for (int k = 1; k < half; ++k) pw[k] = pw[k - 1] * w % MOD;
        for (int s = 0; s < n; s += len)
            for (int k = 0; k < half; ++k) {
                long long u = a[s + k], v = a[s + k + half] * pw[k] % MOD;
                a[s + k] = u + v < MOD ? u + v : u + v - MOD;
                a[s + k + half] = u - v >= 0 ? u - v : u - v + MOD;
            }
    }
    if (invert) {
        long long inv = power(n, MOD - 2);
        for (auto& x : a) x = x * inv % MOD;
    }
}

vector<long long> solve(vector<long long>& a, vector<long long>& b) {
    int need = a.size() + b.size() - 1, size = 1;
    while (size < need) size <<= 1;
    vector<long long> fa(a), fb(b);
    fa.resize(size), fb.resize(size);
    transform(fa, false), transform(fb, false);
    for (int i = 0; i < size; ++i) fa[i] = fa[i] * fb[i] % MOD;
    transform(fa, true);
    fa.resize(need);
    return fa;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Number-theoretic transform modulo 998244353 (primitive root 3).
const MOD: u64 = 998_244_353;
const ROOT: u64 = 3;

fn power(mut base: u64, mut e: u64) -> u64 {
    let mut r = 1;
    base %= MOD;
    while e > 0 {
        if e & 1 == 1 {
            r = r * base % MOD;
        }
        base = base * base % MOD;
        e >>= 1;
    }
    r
}

fn transform(a: &mut [u64], invert: bool) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let mut w = power(ROOT, (MOD - 1) / len as u64);
        if invert {
            w = power(w, MOD - 2);
        }
        let half = len / 2;
        let mut pw = vec![1u64; half];
        for k in 1..half {
            pw[k] = pw[k - 1] * w % MOD;
        }
        for s in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[s + k];
                let v = a[s + k + half] * pw[k] % MOD;
                a[s + k] = (u + v) % MOD;
                a[s + k + half] = (u + MOD - v) % MOD;
            }
        }
        len <<= 1;
    }
    if invert {
        let inv = power(n as u64, MOD - 2);
        for x in a.iter_mut() {
            *x = *x * inv % MOD;
        }
    }
}

pub fn solve(a: Vec<u64>, b: Vec<u64>) -> Vec<u64> {
    let need = a.len() + b.len() - 1;
    let mut size = 1;
    while size < need {
        size <<= 1;
    }
    let mut fa = a.clone();
    let mut fb = b.clone();
    fa.resize(size, 0);
    fb.resize(size, 0);
    transform(&mut fa, false);
    transform(&mut fb, false);
    for i in 0..size {
        fa[i] = fa[i] * fb[i] % MOD;
    }
    transform(&mut fa, true);
    fa.truncate(need);
    fa
}
```

</details>

#### What it costs
`O(n log n)` with `n` the padded size, against `O(n²)` for the double loop or `O(n^1.585)` for Karatsuba. The same
transform multiplies big integers (Schönhage-Strassen), convolves signals, and evaluates sums of independent random
variables, as here.

#### Pitfalls
- Padding to `max(len(a), len(b))` instead of the full product length: the result wraps around (cyclic convolution).
- Forgetting to divide by `n` after the inverse transform.
- Using floating-point FFT for exact counts: rounding errors appear for large values.
- Overflow in C++ or Rust: multiply in 64 bits before reducing modulo the prime.
