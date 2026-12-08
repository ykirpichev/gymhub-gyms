#### The idea
A set of unit jobs is **feasible** exactly when, for every time `d`, at most `d` of its jobs have deadlines `<= d`:
then running them in deadline order meets every deadline.

So process jobs in deadline order and maintain the best feasible set among the jobs seen so far:

1. Add the new job.
2. If the set now has more jobs than its largest deadline allows, drop the cheapest job in the set.

Why the cheapest? All jobs in the set have deadlines `<=` the current one, so any one of them can be dropped to restore
feasibility; dropping the least valuable loses the least. An exchange argument makes this precise: any optimal set
restricted to the jobs seen so far can be swapped toward the greedy set without lowering its value.

#### A solution
```python
import heapq


def solve(jobs):
    heap = []                                  # values of the chosen jobs
    for deadline, value in sorted(jobs):
        heapq.heappush(heap, value)
        if len(heap) > deadline:
            heapq.heappop(heap)                # drop the least valuable
    return sum(heap)
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// By deadline; keep a min-heap of the chosen values and drop the smallest whenever more jobs
// are chosen than the current deadline allows.
long long solve(vector<vector<int>>& jobs) {
    vector<pair<int, int>> sorted;
    for (auto& j : jobs) sorted.emplace_back(j[0], j[1]);
    sort(sorted.begin(), sorted.end());
    priority_queue<long long, vector<long long>, greater<long long>> heap;
    for (auto& [deadline, value] : sorted) {
        heap.push(value);
        if ((long long)heap.size() > deadline) heap.pop();
    }
    long long total = 0;
    while (!heap.empty()) total += heap.top(), heap.pop();
    return total;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// By deadline; keep a min-heap of the chosen values and drop the smallest whenever more jobs
// are chosen than the current deadline allows.
pub fn solve(jobs: Vec<(i64, i64)>) -> i64 {
    let mut sorted = jobs;
    sorted.sort_unstable();
    let mut heap = BinaryHeap::new();
    for (deadline, value) in sorted {
        heap.push(Reverse(value));
        if heap.len() as i64 > deadline {
            heap.pop();
        }
    }
    heap.into_iter().map(|Reverse(v)| v).sum()
}
```

</details>

#### What it costs
`O(n log n)`: the sort plus one push and at most one pop per job. The textbook alternative sorts by value and puts each
job in the latest free hour before its deadline, `O(n²)` naively or `O(n α(n))` with union-find.

#### Pitfalls
- Sorting by value and greedily taking the most valuable job without checking whether it still fits.
- Comparing `len(heap)` with `deadline - 1`: a job with deadline `d` can use hours `0..d-1`, which is `d` slots.
- Allowing deadlines much larger than `n` to create slots that do not matter: they never trigger a pop, which is right.

#### Follow-ups
- Jobs with different durations: "most jobs before their deadlines" is the same heap with durations (drop the
  longest), but maximizing value with durations is a knapsack, NP-hard.
- Return the schedule: pop the heap's jobs and place them in deadline order.
