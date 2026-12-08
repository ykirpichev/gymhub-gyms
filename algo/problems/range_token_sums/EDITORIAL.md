#### The idea
A **prefix sum** array stores, at index `i`, the sum of the first `i` values. One pass builds it, and then any
contiguous range is the difference of two entries:

$$\sum_{k=l}^{r} a_k = P_{r+1} - P_l, \qquad P_0 = 0,\; P_{i+1} = P_i + a_i.$$

The extra `0` at the front is what keeps this formula free of special cases: a range starting at `l = 0` subtracts
`P_0 = 0`.

#### A solution
```python
from itertools import accumulate


def solve(tokens, queries):
    prefix = list(accumulate(tokens, initial=0))
    return [prefix[r + 1] - prefix[l] for l, r in queries]
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// prefix[i] = tokens[0] + ... + tokens[i-1]; a range sum is a difference of two prefixes.
vector<long long> solve(vector<int>& tokens, vector<vector<int>>& queries) {
    vector<long long> prefix(tokens.size() + 1, 0);
    for (size_t i = 0; i < tokens.size(); ++i) prefix[i + 1] = prefix[i] + tokens[i];
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) out.push_back(prefix[q[1] + 1] - prefix[q[0]]);
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// prefix[i] = tokens[0] + ... + tokens[i-1]; a range sum is a difference of two prefixes.
pub fn solve(tokens: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let mut prefix = vec![0i64; tokens.len() + 1];
    for i in 0..tokens.len() {
        prefix[i + 1] = prefix[i] + tokens[i];
    }
    queries.iter().map(|&(l, r)| prefix[r + 1] - prefix[l]).collect()
}
```

</details>

#### What it costs
`O(n)` to build, `O(1)` per query, `O(n + q)` in all, with `O(n)` extra memory. Summing each range is `O(n · q)` in the
worst case.

#### Pitfalls
- A prefix array of length `n` without the leading zero, then `prefix[r] - prefix[l - 1]` with a special case for
  `l = 0` that is easy to get wrong.
- Using `prefix[r] - prefix[l]`, which drops `tokens[r]`.
- In fixed-width languages, overflow: use 64-bit sums.

#### Follow-ups
- The values change between queries (a step's count is corrected): a Fenwick tree keeps both updates and queries at
  `O(log n)`; the range data structures track covers it.
- The average tokens per step over each range, and the range with the largest average of length at least `k`.
