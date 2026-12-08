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

<details><summary>The same in C++</summary>

```cpp
#include <string>
#include <vector>
using namespace std;

// Karatsuba on base-10^4 limbs, least significant first; carries only once, at the end.
static const long long BASE = 10000;

static vector<long long> multiply(const vector<long long>& x, const vector<long long>& y) {
    size_t n = x.size();
    vector<long long> out(2 * n, 0);
    if (n <= 32) {
        for (size_t i = 0; i < n; ++i)
            if (x[i])
                for (size_t j = 0; j < n; ++j) out[i + j] += x[i] * y[j];
        return out;
    }
    size_t h = n / 2, m = n - h;
    vector<long long> x0(x.begin(), x.begin() + h), x1(x.begin() + h, x.end());
    vector<long long> y0(y.begin(), y.begin() + h), y1(y.begin() + h, y.end());
    vector<long long> z0 = multiply(x0, y0), z2 = multiply(x1, y1);
    vector<long long> xs(x1), ys(y1);
    for (size_t i = 0; i < h; ++i) xs[i] += x0[i], ys[i] += y0[i];
    vector<long long> z1 = multiply(xs, ys);
    for (size_t i = 0; i < z0.size(); ++i) out[i] += z0[i], z1[i] -= z0[i];
    for (size_t i = 0; i < z2.size(); ++i) out[i + 2 * h] += z2[i], z1[i] -= z2[i];
    for (size_t i = 0; i < 2 * m; ++i) out[i + h] += z1[i];
    return out;
}

static vector<long long> limbs(const string& s, size_t n) {
    vector<long long> out(n, 0);
    size_t k = 0;
    for (long long end = s.size(); end > 0; end -= 4, ++k) {
        long long start = end >= 4 ? end - 4 : 0;
        out[k] = stoll(s.substr(start, end - start));
    }
    return out;
}

string solve(string& a, string& b) {
    size_t n = max((a.size() + 3) / 4, (b.size() + 3) / 4);
    vector<long long> c = multiply(limbs(a, n), limbs(b, n));
    long long carry = 0;
    for (auto& v : c) {
        carry += v;
        v = carry % BASE;
        carry /= BASE;
    }
    while (carry) c.push_back(carry % BASE), carry /= BASE;
    while (c.size() > 1 && c.back() == 0) c.pop_back();
    string out = to_string(c.back());
    char buf[8];
    for (size_t i = c.size() - 1; i-- > 0;) {
        snprintf(buf, sizeof buf, "%04lld", c[i]);
        out += buf;
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Karatsuba on base-10^4 limbs, least significant first; carries only once, at the end.
const BASE: i64 = 10_000;

fn multiply(x: &[i64], y: &[i64]) -> Vec<i64> {
    let n = x.len();
    let mut out = vec![0i64; 2 * n];
    if n <= 32 {
        for i in 0..n {
            if x[i] != 0 {
                for j in 0..n {
                    out[i + j] += x[i] * y[j];
                }
            }
        }
        return out;
    }
    let h = n / 2;
    let (x0, x1) = x.split_at(h);
    let (y0, y1) = y.split_at(h);
    let z0 = multiply(x0, y0);
    let z2 = multiply(x1, y1);
    let mut xs = x1.to_vec();
    let mut ys = y1.to_vec();
    for i in 0..h {
        xs[i] += x0[i];
        ys[i] += y0[i];
    }
    let mut z1 = multiply(&xs, &ys);
    for (i, v) in z0.iter().enumerate() {
        out[i] += v;
        z1[i] -= v;
    }
    for (i, v) in z2.iter().enumerate() {
        out[i + 2 * h] += v;
        z1[i] -= v;
    }
    for (i, v) in z1.iter().enumerate() {
        out[i + h] += v;
    }
    out
}

fn limbs(s: &str, n: usize) -> Vec<i64> {
    let bytes = s.as_bytes();
    let mut out = vec![0i64; n];
    let mut end = bytes.len();
    let mut k = 0;
    while end > 0 {
        let start = end.saturating_sub(4);
        out[k] = bytes[start..end].iter().fold(0, |acc, d| acc * 10 + (d - b'0') as i64);
        end = start;
        k += 1;
    }
    out
}

pub fn solve(a: String, b: String) -> String {
    let n = ((a.len() + 3) / 4).max((b.len() + 3) / 4);
    let mut c = multiply(&limbs(&a, n), &limbs(&b, n));
    let mut carry = 0;
    for v in c.iter_mut() {
        carry += *v;
        *v = carry % BASE;
        carry /= BASE;
    }
    while carry > 0 {
        c.push(carry % BASE);
        carry /= BASE;
    }
    while c.len() > 1 && *c.last().unwrap() == 0 {
        c.pop();
    }
    let mut out = c.last().unwrap().to_string();
    for v in c[..c.len() - 1].iter().rev() {
        out.push_str(&format!("{:04}", v));
    }
    out
}
```

</details>

#### What it costs
`O(n^1.585)` limb products for `n` limbs and `O(n)` extra memory per level. In C++ and Rust uncarried coefficients
stay far below 2⁶³ at these sizes: each one is at most a few hundred times the largest true convolution coefficient,
about `n · 10⁸`.

#### Pitfalls
- Carrying inside the recursion: it is not needed, and getting `z1`'s subtraction right with carries is error-prone.
- Splitting `x` and `y` at different points when their lengths differ: pad both to the same length first.
- Recursing down to single limbs: the call overhead makes it slower than schoolbook below a few dozen limbs.
- Dropping a zero inside a limb when printing: limbs after the first need all 4 digits (`0042`).
