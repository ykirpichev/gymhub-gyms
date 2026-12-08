#### The idea
Two passes. A right-to-left patience-sorting pass computes, for every position, the longest chain that starts there. Then a left-to-right greedy pass picks, at each step, the earliest checkpoint that is below the previous loss and can still start a chain of the remaining length. A smaller index at any step makes the whole list lexicographically smaller, and the `longest` values guarantee that the greedy pick can always be completed.

#### A solution
```python
import bisect


def solve(losses):
    n = len(losses)
    longest, tails = [0] * n, []
    for i in range(n - 1, -1, -1):              # right to left: chains read backwards increase
        pos = bisect.bisect_left(tails, losses[i])
        if pos == len(tails):
            tails.append(losses[i])
        else:
            tails[pos] = losses[i]
        longest[i] = pos + 1
    need, bound, i, chain = len(tails), float("inf"), 0, []
    while need:
        while longest[i] < need or losses[i] >= bound:
            i += 1
        chain.append(i)
        bound, need, i = losses[i], need - 1, i + 1
    return chain
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <limits>
#include <vector>
using namespace std;

// longest[i]: the longest strictly decreasing chain starting at i (patience sorting from the
// right). Then build the chain greedily from the left, taking the first index that still allows
// a chain of the needed length: that gives the lexicographically smallest indices.
vector<int> solve(vector<double>& losses) {
    int n = losses.size();
    vector<int> longest(n);
    vector<double> tails;
    for (int i = n - 1; i >= 0; --i) {
        auto it = lower_bound(tails.begin(), tails.end(), losses[i]);
        longest[i] = it - tails.begin() + 1;
        if (it == tails.end()) tails.push_back(losses[i]);
        else *it = losses[i];
    }
    vector<int> chain;
    int need = tails.size(), i = 0;
    double bound = numeric_limits<double>::infinity();
    while (need) {
        while (longest[i] < need || losses[i] >= bound) ++i;
        chain.push_back(i);
        bound = losses[i++];
        --need;
    }
    return chain;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// longest[i]: the longest strictly decreasing chain starting at i (patience sorting from the
// right). Then build the chain greedily from the left, taking the first index that still allows
// a chain of the needed length: that gives the lexicographically smallest indices.
pub fn solve(losses: Vec<f64>) -> Vec<usize> {
    let n = losses.len();
    let mut longest = vec![0usize; n];
    let mut tails: Vec<f64> = Vec::new();
    for i in (0..n).rev() {
        let pos = tails.partition_point(|&t| t < losses[i]);
        if pos == tails.len() {
            tails.push(losses[i]);
        } else {
            tails[pos] = losses[i];
        }
        longest[i] = pos + 1;
    }
    let mut chain = Vec::new();
    let (mut need, mut bound, mut i) = (tails.len(), f64::INFINITY, 0usize);
    while need > 0 {
        while longest[i] < need || losses[i] >= bound {
            i += 1;
        }
        chain.push(i);
        bound = losses[i];
        need -= 1;
        i += 1;
    }
    chain
}
```

</details>

`bisect_left` makes the comparison strict: an equal loss replaces a tail instead of extending it, so equal losses never chain.

#### What it costs
`O(n log n)` for the first pass and `O(n)` for the second, with `O(n)` memory. This is the longest increasing subsequence, a classic since Schensted (1961). The "per-position length, then greedy reconstruction" pattern is the general way to turn a dynamic program's optimum value into a canonical optimal solution.

#### Pitfalls
- Reconstructing from the standard left-to-right pass's parent pointers: you get **a** longest chain, usually not the lexicographically smallest.
- `bisect_right` instead of `bisect_left`: equal losses then extend chains, which the spec forbids.
- Requiring `longest[i] == need` instead of `>= need` in the greedy pass: a checkpoint that starts an even longer chain can also start a shorter one.
