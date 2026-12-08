#### The idea
Keep `tails[k]` = the smallest last value of any strictly increasing subsequence of length `k + 1` found so far. A
smaller tail is always better, since it leaves more room to extend. `tails` is strictly increasing (a subsequence of
length `k + 2` contains one of length `k + 1` with a smaller tail), so a new value `x`:

- extends the longest subsequence if it is larger than every tail (append);
- otherwise replaces the first tail `≥ x`, making that length's tail smaller.

Walking `[4, 8, 1, 6, 2, 9, 3, 5]`:

| x | tails after |
|---|---|
| 4 | [4] |
| 8 | [4, 8] |
| 1 | [1, 8] |
| 6 | [1, 6] |
| 2 | [1, 2] |
| 9 | [1, 2, 9] |
| 3 | [1, 2, 3] |
| 5 | [1, 2, 3, 5] |

`tails` is not itself a subsequence of the input in general; only its length is the answer.

#### A solution
```python
import bisect


def solve(nums):
    tails = []
    for x in nums:
        i = bisect.bisect_left(tails, x)   # first tail >= x: equal values do not extend
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Patience sorting: tails[i] is the smallest tail of an increasing subsequence of length i + 1.
int solve(vector<int>& nums) {
    vector<int> tails;
    for (int x : nums) {
        auto it = lower_bound(tails.begin(), tails.end(), x);
        if (it == tails.end()) tails.push_back(x);
        else *it = x;
    }
    return tails.size();
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Patience sorting: tails[i] is the smallest tail of an increasing subsequence of length i + 1.
pub fn solve(nums: Vec<i64>) -> usize {
    let mut tails: Vec<i64> = Vec::new();
    for x in nums {
        let i = tails.partition_point(|&t| t < x);
        if i == tails.len() {
            tails.push(x);
        } else {
            tails[i] = x;
        }
    }
    tails.len()
}
```

</details>

#### What it costs
`O(n log n)` time and `O(L)` memory, where `L` is the answer. The textbook DP is `O(n²)`: 4·10¹⁰ steps for the
benchmark. To recover the subsequence itself, store for each element the index of its predecessor (the element at
`tails[i − 1]` when it was placed) and walk back from the last tail. For non-decreasing subsequences, use
`bisect_right` instead. The same structure computes the longest chain of nested envelopes (sort by width, then LIS on
height) and the minimum number of piles in patience sorting.

#### Pitfalls
- `bisect_right` for a strictly increasing subsequence: equal values then extend the run.
- Returning `tails` as if it were the subsequence.
- Confusing subsequence with subarray (contiguous), which is a simple linear scan.
