#### The idea
**Manacher's algorithm** is the Z-function idea applied to palindromes: information inside the right-most known
palindrome is mirrored, so each centre starts from its mirror's radius, capped at the window's edge. Every naive
comparison that succeeds pushes `r` right, so the whole thing is `O(n)`. `d1[i]` counts odd palindromes centred at
`i` and `d2[i]` even ones, so `sum(d1) + sum(d2)` is the number of palindromic substrings.

```mermaid
flowchart LR
    A["mirror j = l + r - i"] --> B["start radius = min(d[j], r - i + 1)"]
    B --> C["expand while s[i - k] == s[i + k]"]
    C --> D["update [l, r] if it reaches further"]
```

#### A solution
```python
def solve(s):
    n = len(s)
    d1 = [0] * n                      # odd: s[i-k+1 .. i+k-1] is a palindrome for k <= d1[i]
    l, r = 0, -1
    for i in range(n):
        k = 1 if i > r else min(d1[l + r - i], r - i + 1)
        while i - k >= 0 and i + k < n and s[i - k] == s[i + k]:
            k += 1
        d1[i] = k
        if i + k - 1 > r:
            l, r = i - k + 1, i + k - 1
    d2 = [0] * n                      # even: s[i-k .. i+k-1] is a palindrome for k <= d2[i]
    l, r = 0, -1
    for i in range(n):
        k = 0 if i > r else min(d2[l + r - i + 1], r - i + 1)
        while i - k - 1 >= 0 and i + k < n and s[i - k - 1] == s[i + k]:
            k += 1
        d2[i] = k
        if i + k - 1 > r:
            l, r = i - k, i + k - 1
    best_len, best_start = 0, 0
    for i in range(n):
        for length, start in ((2 * d1[i] - 1, i - d1[i] + 1), (2 * d2[i], i - d2[i])):
            if length > best_len or (length == best_len and start < best_start):
                best_len, best_start = length, start
    return [sum(d1) + sum(d2), best_start, best_len]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Manacher: d1 (odd centres) and d2 (even centres) from mirrored radii inside the right-most palindrome.
vector<long long> solve(string& s) {
    int n = s.size();
    vector<int> d1(n), d2(n);
    for (int i = 0, l = 0, r = -1; i < n; ++i) {
        int k = i > r ? 1 : min(d1[l + r - i], r - i + 1);
        while (i - k >= 0 && i + k < n && s[i - k] == s[i + k]) ++k;
        d1[i] = k;
        if (i + k - 1 > r) l = i - k + 1, r = i + k - 1;
    }
    for (int i = 0, l = 0, r = -1; i < n; ++i) {
        int k = i > r ? 0 : min(d2[l + r - i + 1], r - i + 1);
        while (i - k - 1 >= 0 && i + k < n && s[i - k - 1] == s[i + k]) ++k;
        d2[i] = k;
        if (i + k - 1 > r) l = i - k, r = i + k - 1;
    }
    long long count = 0;
    int best_len = 0, best_start = 0;
    for (int i = 0; i < n; ++i) {
        count += d1[i] + d2[i];
        int cands[2][2] = {{2 * d1[i] - 1, i - d1[i] + 1}, {2 * d2[i], i - d2[i]}};
        for (auto& c : cands)
            if (c[0] > best_len || (c[0] == best_len && c[1] < best_start)) best_len = c[0], best_start = c[1];
    }
    return {count, best_start, best_len};
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Manacher: d1 (odd centres) and d2 (even centres) from mirrored radii inside the right-most palindrome.
pub fn solve(s: String) -> Vec<i64> {
    let s = s.as_bytes();
    let n = s.len() as i64;
    let at = |i: i64| s[i as usize];
    let mut d1 = vec![0i64; n as usize];
    let (mut l, mut r) = (0i64, -1i64);
    for i in 0..n {
        let mut k = if i > r { 1 } else { d1[(l + r - i) as usize].min(r - i + 1) };
        while i - k >= 0 && i + k < n && at(i - k) == at(i + k) {
            k += 1;
        }
        d1[i as usize] = k;
        if i + k - 1 > r {
            l = i - k + 1;
            r = i + k - 1;
        }
    }
    let mut d2 = vec![0i64; n as usize];
    l = 0;
    r = -1;
    for i in 0..n {
        let mut k = if i > r { 0 } else { d2[(l + r - i + 1) as usize].min(r - i + 1) };
        while i - k - 1 >= 0 && i + k < n && at(i - k - 1) == at(i + k) {
            k += 1;
        }
        d2[i as usize] = k;
        if i + k - 1 > r {
            l = i - k;
            r = i + k - 1;
        }
    }
    let (mut count, mut best_len, mut best_start) = (0i64, 0i64, 0i64);
    for i in 0..n {
        let (a, b) = (d1[i as usize], d2[i as usize]);
        count += a + b;
        for &(len, start) in &[(2 * a - 1, i - a + 1), (2 * b, i - b)] {
            if len > best_len || (len == best_len && start < best_start) {
                best_len = len;
                best_start = start;
            }
        }
    }
    vec![count, best_start, best_len]
}
```

</details>

#### What it costs
`O(n)` time and memory. Expanding around each centre is `O(n²)` in the worst case (`aaaa…a`); a suffix structure
on `s` and its reverse also works but is heavier. An eertree (palindromic tree) counts distinct palindromes in `O(n)`.

#### Pitfalls
- Expanding from radius 1 at every centre: quadratic on a run of one letter.
- Off-by-one in the even-centre mirror (`l + r − i + 1`).
- Forgetting that ties go to the leftmost start.
- A 32-bit count in C++ or Rust.
