#### The idea
Binary search on the answer, then construct. Checking a guess `B` is a greedy `O(n)` pass, and feasibility is monotone in `B`, so `O(log(sum))` checks find the smallest feasible bottleneck. A second greedy pass turns that bottleneck into the front-loaded split.

#### A solution
```python
def stages_needed(costs, limit):
    count, load = 1, 0
    for c in costs:
        if load + c > limit:
            count += 1
            load = 0
        load += c
    return count


def solve(costs, stages):
    lo, hi = max(costs), sum(costs)
    while lo < hi:
        mid = (lo + hi) // 2
        if stages_needed(costs, mid) <= stages:
            hi = mid
        else:
            lo = mid + 1
    sizes, i, n = [], 0, len(costs)
    for s in range(stages):
        later = stages - s - 1
        load, j = 0, i
        while j < n - later and load + costs[j] <= lo:   # fits, and leaves a layer per later stage
            load += costs[j]
            j += 1
        sizes.append(j - i)
        i = j
    return [lo, sizes]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
using namespace std;

static int stages_needed(const vector<int>& costs, long long limit) {
    int count = 1;
    long long load = 0;
    for (int c : costs) {
        if (load + c > limit) {
            ++count;
            load = 0;
        }
        load += c;
    }
    return count;
}

// Binary search the bottleneck, then front-load: each stage takes as many layers as fit,
// leaving one layer for every later stage.
pair<long long, vector<int>> solve(vector<int>& costs, int stages) {
    long long lo = *max_element(costs.begin(), costs.end());
    long long hi = accumulate(costs.begin(), costs.end(), 0LL);
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (stages_needed(costs, mid) <= stages) hi = mid;
        else lo = mid + 1;
    }
    vector<int> sizes;
    int n = costs.size(), i = 0;
    for (int s = 0; s < stages; ++s) {
        int later = stages - s - 1, j = i;
        long long load = 0;
        while (j < n - later && load + costs[j] <= lo) load += costs[j++];
        sizes.push_back(j - i);
        i = j;
    }
    return {lo, sizes};
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
fn stages_needed(costs: &[i64], limit: i64) -> usize {
    let (mut count, mut load) = (1usize, 0i64);
    for &c in costs {
        if load + c > limit {
            count += 1;
            load = 0;
        }
        load += c;
    }
    count
}

// Binary search the bottleneck, then front-load: each stage takes as many layers as fit,
// leaving one layer for every later stage.
pub fn solve(costs: Vec<i64>, stages: usize) -> (i64, Vec<usize>) {
    let mut lo = *costs.iter().max().unwrap();
    let mut hi: i64 = costs.iter().sum();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if stages_needed(&costs, mid) <= stages {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let n = costs.len();
    let mut sizes = Vec::with_capacity(stages);
    let mut i = 0;
    for s in 0..stages {
        let later = stages - s - 1;
        let (mut j, mut load) = (i, 0i64);
        while j < n - later && load + costs[j] <= lo {
            load += costs[j];
            j += 1;
        }
        sizes.push(j - i);
        i = j;
    }
    (lo, sizes)
}
```

</details>

Why the construction always finishes: with bottleneck `lo`, the remaining layers after each greedy stage need at most as many stages as are left, because the greedy count of a suffix only shrinks as the suffix gets shorter. And the `n - later` bound guarantees that no later stage is empty.

#### What it costs
`O(n log S)` time, with `S = sum(costs)`, and `O(1)` extra memory besides the output. A dynamic program over (layers, stages) also gives the bottleneck, but in `O(n^2 * stages)`. Real pipeline planners (GPipe, Megatron's layer assignment) balance the same quantity, usually with costs measured by profiling, and they front-load or back-load deliberately: the last stage often also holds the loss and the output projection.

#### Pitfalls
- Starting the search below `max(costs)`: no bottleneck smaller than one layer exists.
- Front-loading without reserving layers: the first stages swallow everything and later stages end up empty.
- Returning the greedy split from the feasibility check: it may use fewer stages than asked.
