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

#### What it costs
`O(n)` to build and `O(log n)` per query. A suffix array with an LCP array and a range-minimum structure answers each
query in `O(1)` exactly, at a higher build cost (see the string indexes deep dive). In C++ and Rust, multiply
modulo `2^61 − 1` with a 128-bit product.

#### Pitfalls
- A small modulus (say `10^9 + 7`) with many comparisons: collisions become likely. Use `2^61 − 1` or two moduli.
- A fixed, guessable base on adversarial input.
- Binary searching past the end of the shorter suffix.
- Overflowing the multiplication in C++ or Rust: use a 128-bit product.
