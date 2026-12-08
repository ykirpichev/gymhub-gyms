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

#### What it costs
`O(n)` time and memory. Expanding around each centre is `O(n²)` in the worst case (`aaaa…a`); a suffix structure
on `s` and its reverse also works but is heavier. An eertree (palindromic tree) counts distinct palindromes in `O(n)`.

#### Pitfalls
- Expanding from radius 1 at every centre: quadratic on a run of one letter.
- Off-by-one in the even-centre mirror (`l + r − i + 1`).
- Forgetting that ties go to the leftmost start.
- A 32-bit count in C++ or Rust.
