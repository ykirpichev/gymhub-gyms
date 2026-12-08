#### The idea
Let `D[i][j]` be the distance between the first `i` characters of `a` and the first `j` of `b`. The last step of the
best edit sequence is a delete, an insert, or a replace (free when the characters match):

$$D[i][j] = \min\big(D[i-1][j] + 1,\; D[i][j-1] + 1,\; D[i-1][j-1] + [a_i \ne b_j]\big)$$

with `D[i][0] = i` and `D[0][j] = j`. Each row depends only on the row above, so keep two rows.

```mermaid
flowchart LR
    A["D[i−1][j−1]"] -->|"replace or match"| D["D[i][j]"]
    B["D[i−1][j]"] -->|"delete a_i"| D
    C["D[i][j−1]"] -->|"insert b_j"| D
```

#### A solution
```python
def solve(a, b):
    if len(a) < len(b):
        a, b = b, a                        # keep the rolling row over the shorter string
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <numeric>
#include <string>
#include <vector>
using namespace std;

int solve(string& a, string& b) {
    const string& outer = a.size() >= b.size() ? a : b;
    const string& inner = a.size() >= b.size() ? b : a;
    int m = inner.size();
    vector<int> row(m + 1);  // one rolling row plus a saved diagonal value
    iota(row.begin(), row.end(), 0);
    for (int i = 1; i <= (int)outer.size(); ++i) {
        int diagonal = row[0];
        row[0] = i;
        char ca = outer[i - 1];
        for (int j = 1; j <= m; ++j) {
            int up = row[j];
            row[j] = ca == inner[j - 1] ? diagonal : 1 + min({diagonal, up, row[j - 1]});
            diagonal = up;
        }
    }
    return row[m];
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Two rolling rows of the DP table: prev is row i-1, cur is row i.
pub fn solve(a: String, b: String) -> i64 {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut prev: Vec<i64> = (0..=b.len() as i64).collect();
    let mut cur = vec![0i64; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i as i64;
        for j in 1..=b.len() {
            let replace = prev[j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = replace.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
```

</details>

Edit distance is symmetric, so swapping the strings does not change the answer.

#### What it costs
`O(n·m)` time and `O(min(n, m))` memory. For two 2,000-character strings that is 4 million cell updates, about half a
second in plain Python, so the tight inner loop matters. When the distance is known to be at most `d`, only a diagonal band of
width `2d + 1` matters (`O(n·d)`), and Myers' bit-parallel algorithm does 64 cells per machine word. Recovering the
actual edits needs the full table or Hirschberg's divide and conquer.

#### Pitfalls
- Off-by-one between string indices and table indices (`a[i-1]` against `D[i]`).
- Forgetting the base row and column (`D[i][0] = i`).
- Memoised recursion in Python: 4 million frames of overhead and the recursion limit.
- Copying the whole row with `prev = cur[:]` inside the inner loop instead of once per row.
