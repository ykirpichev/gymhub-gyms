#### The idea
**Divide and conquer** with a saved multiplication. By the master method, `a = 3` subproblems of size `n / 2` with
linear combining work give `O(n^log₂3)`. For 12,000 digits (3,000 limbs) that is roughly 9× fewer limb products than
schoolbook; the gap widens with size. Faster still: Toom-Cook splits into more parts, and FFT-based methods reach
`O(n log n)`.

```mermaid
flowchart TB
    A["x·y (n limbs)"] --> B["z0 = x0·y0"]
    A --> C["z2 = x1·y1"]
    A --> D["(x0+x1)·(y0+y1)"]
    D --> E["z1 = that − z0 − z2"]
    B --> F["z2·B² + z1·B + z0"]
    C --> F
    E --> F
```

#### A solution
```python
BASE, WIDTH, SMALL = 10_000, 4, 32


def _limbs(s):
    # little-endian base-10^4 limbs: "123456789" -> [6789, 2345, 1]
    return [int(s[max(0, i - WIDTH):i]) for i in range(len(s), 0, -WIDTH)]


def _multiply(x, y):
    # x and y have the same length n; returns 2n coefficients, not yet carried
    n = len(x)
    if n <= SMALL:
        out = [0] * (2 * n)
        for i, xi in enumerate(x):
            if xi:
                for j, yj in enumerate(y):
                    out[i + j] += xi * yj
        return out
    h = n // 2
    x0, x1, y0, y1 = x[:h], x[h:], y[:h], y[h:]
    z0 = _multiply(x0 + [0] * (n - 2 * h), y0 + [0] * (n - 2 * h))
    z2 = _multiply(x1, y1)
    xs = [a + b for a, b in zip(x0 + [0] * (n - 2 * h), x1)]
    ys = [a + b for a, b in zip(y0 + [0] * (n - 2 * h), y1)]
    z1 = _multiply(xs, ys)
    out = [0] * (2 * n)
    for i, v in enumerate(z0):
        out[i] += v
        z1[i] -= v
    for i, v in enumerate(z2):
        out[i + 2 * h] += v
        z1[i] -= v
    for i, v in enumerate(z1):
        out[i + h] += v
    return out


def solve(a, b):
    x, y = _limbs(a), _limbs(b)
    n = max(len(x), len(y))
    coeffs = _multiply(x + [0] * (n - len(x)), y + [0] * (n - len(y)))
    limbs, carry = [], 0
    for c in coeffs:
        carry += c
        limbs.append(carry % BASE)
        carry //= BASE
    while carry:
        limbs.append(carry % BASE)
        carry //= BASE
    while len(limbs) > 1 and limbs[-1] == 0:
        limbs.pop()
    return str(limbs[-1]) + "".join(f"{v:04d}" for v in reversed(limbs[:-1]))
```

#### What it costs
`O(n^1.585)` limb products for `n` limbs and `O(n)` extra memory per level. In C++ and Rust uncarried coefficients
stay far below 2⁶³ at these sizes: each one is at most a few hundred times the largest true convolution coefficient,
about `n · 10⁸`.

#### Pitfalls
- Carrying inside the recursion: it is not needed, and getting `z1`'s subtraction right with carries is error-prone.
- Splitting `x` and `y` at different points when their lengths differ: pad both to the same length first.
- Recursing down to single limbs: the call overhead makes it slower than schoolbook below a few dozen limbs.
- Dropping a zero inside a limb when printing: limbs after the first need all 4 digits (`0042`).
