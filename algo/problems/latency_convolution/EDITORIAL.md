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

#### What it costs
`O(n log n)` with `n` the padded size, against `O(n²)` for the double loop or `O(n^1.585)` for Karatsuba. The same
transform multiplies big integers (Schönhage-Strassen), convolves signals, and evaluates sums of independent random
variables, as here.

#### Pitfalls
- Padding to `max(len(a), len(b))` instead of the full product length: the result wraps around (cyclic convolution).
- Forgetting to divide by `n` after the inverse transform.
- Using floating-point FFT for exact counts: rounding errors appear for large values.
- Overflow in C++ or Rust: multiply in 64 bits before reducing modulo the prime.
