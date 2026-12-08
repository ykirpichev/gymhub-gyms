#### The idea
Sort the jobs by end time and sweep: take a job whenever it starts at or after the end of the last job taken.

**Why earliest end is safe (an exchange argument).** Take any optimal schedule and let `g` be the job with the earliest
end overall. If the optimal schedule's first job is not `g`, swap it for `g`: `g` ends no later, so it overlaps nothing
the first job did not, and the schedule stays valid with the same number of jobs. So some optimal schedule starts with
`g`. Remove `g` and everything overlapping it, and the same argument applies to the rest.

Other natural rules fail:

| Rule            | Counter-example                    | Greedy takes | Best |
| --------------- | ---------------------------------- | ------------ | ---- |
| earliest start  | `[0, 10] [1, 2] [3, 4]`            | 1            | 2    |
| shortest first  | `[0, 5] [4, 7] [6, 11]`            | 1            | 2    |

#### A solution
```python
def solve(jobs):
    count = 0
    free_at = float("-inf")
    for start, end in sorted(jobs, key=lambda job: job[1]):
        if start >= free_at:
            count += 1
            free_at = end
    return count
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Earliest finish first: take every job that starts after the last taken job ends.
int solve(vector<vector<int>>& jobs) {
    vector<pair<int, int>> byEnd;  // (end, start)
    for (auto& j : jobs) byEnd.emplace_back(j[1], j[0]);
    sort(byEnd.begin(), byEnd.end());
    int count = 0;
    long long freeAt = LLONG_MIN;
    for (auto& [end, start] : byEnd) {
        if (start >= freeAt) {
            ++count;
            freeAt = end;
        }
    }
    return count;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Earliest finish first: take every job that starts after the last taken job ends.
pub fn solve(jobs: Vec<(i64, i64)>) -> usize {
    let mut by_end: Vec<(i64, i64)> = jobs.iter().map(|&(s, e)| (e, s)).collect();
    by_end.sort_unstable();
    let (mut count, mut free_at) = (0usize, i64::MIN);
    for (end, start) in by_end {
        if start >= free_at {
            count += 1;
            free_at = end;
        }
    }
    count
}
```

</details>

#### What it costs
`O(n log n)` for the sort, `O(n)` for the sweep.

#### Pitfalls
- Sorting by start time.
- Using `>` instead of `>=`: the intervals are half-open, so a job may start the moment the previous one ends.
- Sorting by end with the sweep updating `free_at` to the **max** of ends: with this order, the last taken job's end
  is already the latest.

#### Follow-ups
- Jobs with weights (value per job): greedy no longer works; sort by end and use DP with binary search for the last
  compatible job.
- The fewest GPUs that run **all** jobs: a different greedy, the sweep in "Fewest meeting rooms".
