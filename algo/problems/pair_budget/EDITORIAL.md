#### The idea
Sort the sizes ascending. Keep `lo` at the smallest unprocessed model and `hi` at the largest.

- If `a[lo] + a[hi] <= budget`: `a[lo]` fits with `a[hi]`, and every model between them is no larger than `a[hi]`,
  so `a[lo]` fits with all of them. That is `hi - lo` pairs. Every pair involving `a[lo]` is now counted: `lo += 1`.
- Otherwise `a[hi]` does not fit even with the smallest remaining model, so it fits with none: `hi -= 1`.

Each step discards one model for good, so the walk takes `n` steps.

<figure class="diagram"><svg viewBox="0 0 520 100" width="520" role="img" aria-label="Sorted sizes with two pointers">
<rect x="20" y="30" width="80" height="30" class="d-a"/><text x="60" y="50" class="d-text" text-anchor="middle">10</text>
<rect x="100" y="30" width="80" height="30" class="d-fill"/><text x="140" y="50" class="d-text" text-anchor="middle">20</text>
<rect x="180" y="30" width="80" height="30" class="d-fill"/><text x="220" y="50" class="d-text" text-anchor="middle">30</text>
<rect x="260" y="30" width="80" height="30" class="d-fill"/><text x="300" y="50" class="d-text" text-anchor="middle">45</text>
<rect x="340" y="30" width="80" height="30" class="d-b"/><text x="380" y="50" class="d-text" text-anchor="middle">50</text>
<text x="60" y="80" class="d-muted" text-anchor="middle">lo</text>
<text x="380" y="80" class="d-muted" text-anchor="middle">hi</text>
<text x="470" y="50" class="d-text" text-anchor="middle">10+50 fits: +4</text>
</svg>
<figcaption>10 fits with 50, so it fits with 20, 30 and 45 too: four pairs counted in one step.</figcaption></figure>

#### A solution
```python
def solve(sizes, budget):
    a = sorted(sizes)
    lo, hi = 0, len(a) - 1
    pairs = 0
    while lo < hi:
        if a[lo] + a[hi] <= budget:
            pairs += hi - lo       # a[lo] pairs with every model in lo+1..hi
            lo += 1
        else:
            hi -= 1                # a[hi] fits with nobody left
    return pairs
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Sort, then two pointers: if the smallest and largest fit, every model between them fits
// with the smallest too.
long long solve(vector<int>& sizes, int budget) {
    vector<long long> a(sizes.begin(), sizes.end());
    sort(a.begin(), a.end());
    long long pairs = 0;
    long long lo = 0, hi = (long long)a.size() - 1;
    while (lo < hi) {
        if (a[lo] + a[hi] <= budget) {
            pairs += hi - lo;
            ++lo;
        } else {
            --hi;
        }
    }
    return pairs;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Sort, then two pointers: if the smallest and largest fit, every model between them fits
// with the smallest too.
pub fn solve(sizes: Vec<i64>, budget: i64) -> i64 {
    let mut a = sizes;
    a.sort_unstable();
    let mut pairs = 0i64;
    if a.len() < 2 {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, a.len() - 1);
    while lo < hi {
        if a[lo] + a[hi] <= budget {
            pairs += (hi - lo) as i64;
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    pairs
}
```

</details>

#### What it costs
`O(n log n)` for the sort and `O(n)` for the walk. Checking all pairs is `O(n²)`: 2 · 10^10 sums for the benchmark.
An alternative is a binary search per element (`bisect_right(a, budget - a[i], i + 1)`), also `O(n log n)`.

#### Pitfalls
- Counting a model with itself, or each pair twice: the pointers must stay strictly apart (`lo < hi`).
- Adding 1 per fitting pair instead of `hi - lo`: still correct only if you also move `hi`, and then you miss pairs.
- Forgetting to sort.

#### Follow-ups
- Count pairs whose sum is **exactly** the budget, with repeated sizes.
- The same with three models per GPU (sort, fix one, two pointers on the rest: `O(n²)`).
