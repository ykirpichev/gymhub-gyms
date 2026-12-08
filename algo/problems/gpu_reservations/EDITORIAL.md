#### The idea
A **difference array** is the inverse of a prefix sum. Store `D[d] = usage[d] − usage[d − 1]`. A reservation changes
the usage in exactly two places: it rises by `gpus` on day `start` and falls by `gpus` on day `end`. So each
reservation is two `O(1)` updates to `D`, however long it is, and one prefix-sum pass over `D` recovers every day's
usage.

<figure class="diagram"><svg viewBox="0 0 520 130" width="520" role="img" aria-label="Reservation bars and the difference array">
<rect x="20" y="20" width="240" height="20" class="d-a"/><text x="140" y="35" class="d-text" text-anchor="middle">[0, 3) 8 GPUs</text>
<rect x="180" y="45" width="240" height="20" class="d-b"/><text x="300" y="60" class="d-text" text-anchor="middle">[2, 5) 4 GPUs</text>
<rect x="340" y="70" width="160" height="20" class="d-c"/><text x="420" y="85" class="d-text" text-anchor="middle">[4, 6) 2 GPUs</text>
<text x="60" y="115" class="d-text" text-anchor="middle">+8</text>
<text x="220" y="115" class="d-text" text-anchor="middle">+4</text>
<text x="300" y="115" class="d-text" text-anchor="middle">−8</text>
<text x="380" y="115" class="d-text" text-anchor="middle">+2</text>
<text x="460" y="115" class="d-text" text-anchor="middle">−4</text>
</svg>
<figcaption>Each bar adds one change where it starts and one where it ends; the running sum is the usage.</figcaption></figure>

#### A solution
```python
def solve(days, reservations):
    diff = [0] * (days + 1)
    for start, end, gpus in reservations:
        diff[start] += gpus
        diff[end] -= gpus
    usage = []
    running = 0
    for d in range(days):
        running += diff[d]
        usage.append(running)
    return usage
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Difference array: +gpus at start, -gpus at end; a running sum gives each day's usage.
vector<long long> solve(int days, vector<vector<int>>& reservations) {
    vector<long long> diff(days + 1, 0);
    for (auto& r : reservations) {
        diff[r[0]] += r[2];
        diff[r[1]] -= r[2];
    }
    vector<long long> usage(days);
    long long running = 0;
    for (int d = 0; d < days; ++d) usage[d] = running += diff[d];
    return usage;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Difference array: +gpus at start, -gpus at end; a running sum gives each day's usage.
pub fn solve(days: usize, reservations: Vec<(usize, usize, i64)>) -> Vec<i64> {
    let mut diff = vec![0i64; days + 1];
    for &(start, end, gpus) in &reservations {
        diff[start] += gpus;
        diff[end] -= gpus;
    }
    let mut running = 0i64;
    diff[..days]
        .iter()
        .map(|d| {
            running += d;
            running
        })
        .collect()
}
```

</details>

#### What it costs
`O(days + r)` time and `O(days)` memory. Adding each reservation day by day is `O(sum of lengths)`, up to
`O(days · r)`.

#### Pitfalls
- A `diff` array of length `days`, which breaks for reservations that end on the last day (`end = days`).
- Subtracting at `end - 1` instead of `end`: the ranges are half-open.
- Applying the prefix sum **before** all updates are in.

#### Follow-ups
- Only the peak and the day it first happens: the same pass, tracking the maximum. When days run to 10^9, sort the
  `2r` change points instead (the sweep in "Peak memory").
- Reservations in two dimensions (GPUs by day and by rack): a 2D difference array, four updates per rectangle.
