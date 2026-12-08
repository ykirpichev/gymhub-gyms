#### The idea
Extend prefix sums to two dimensions. `S[i][j]` holds the sum of every cell above and to the left: rows `0..i−1`,
columns `0..j−1`. A row and a column of zeros in front remove all edge cases.

Building it uses **inclusion-exclusion**: the region up to `(i, j)` is the cell itself, plus the region above, plus the
region to the left, minus their overlap, which was added twice.

$$S_{i+1,j+1} = g_{i,j} + S_{i,j+1} + S_{i+1,j} - S_{i,j}$$

Querying uses it the other way round:

$$\text{sum}(r_1..r_2, c_1..c_2) = S_{r_2+1,c_2+1} - S_{r_1,c_2+1} - S_{r_2+1,c_1} + S_{r_1,c_1}$$

<figure class="diagram"><svg viewBox="0 0 300 200" width="300" role="img" aria-label="Inclusion-exclusion over four corner rectangles">
<rect x="20" y="20" width="240" height="160" class="d-box"/>
<rect x="120" y="90" width="140" height="90" class="d-a"/><text x="190" y="140" class="d-text" text-anchor="middle">query</text>
<rect x="20" y="20" width="100" height="70" class="d-c"/><text x="70" y="60" class="d-text" text-anchor="middle">added back</text>
<rect x="120" y="20" width="140" height="70" class="d-fill"/><text x="190" y="60" class="d-muted" text-anchor="middle">above: subtract</text>
<rect x="20" y="90" width="100" height="90" class="d-fill"/><text x="70" y="140" class="d-muted" text-anchor="middle">left: subtract</text>
</svg>
<figcaption>Whole corner sum, minus the strip above, minus the strip to the left, plus the top-left corner subtracted twice.</figcaption></figure>

#### A solution
```python
def solve(grid, queries):
    rows, cols = len(grid), len(grid[0])
    S = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows):
        above, here, g = S[i], S[i + 1], grid[i]
        running = 0                          # sum of g[0..j]
        for j in range(cols):
            running += g[j]
            here[j + 1] = above[j + 1] + running
    out = []
    for r1, c1, r2, c2 in queries:
        out.append(S[r2 + 1][c2 + 1] - S[r1][c2 + 1] - S[r2 + 1][c1] + S[r1][c1])
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// S[i][j] = sum of grid[0..i-1][0..j-1]; a rectangle is four corners of S (inclusion-exclusion).
vector<long long> solve(vector<vector<int>>& grid, vector<vector<int>>& queries) {
    size_t rows = grid.size(), cols = grid[0].size();
    vector<vector<long long>> S(rows + 1, vector<long long>(cols + 1, 0));
    for (size_t i = 0; i < rows; ++i) {
        long long running = 0;
        for (size_t j = 0; j < cols; ++j) {
            running += grid[i][j];
            S[i + 1][j + 1] = S[i][j + 1] + running;
        }
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int r1 = q[0], c1 = q[1], r2 = q[2], c2 = q[3];
        out.push_back(S[r2 + 1][c2 + 1] - S[r1][c2 + 1] - S[r2 + 1][c1] + S[r1][c1]);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// S[i][j] = sum of grid[0..i-1][0..j-1]; a rectangle is four corners of S (inclusion-exclusion).
pub fn solve(grid: Vec<Vec<i64>>, queries: Vec<(usize, usize, usize, usize)>) -> Vec<i64> {
    let (rows, cols) = (grid.len(), grid[0].len());
    let mut s = vec![vec![0i64; cols + 1]; rows + 1];
    for i in 0..rows {
        let mut running = 0i64;
        for j in 0..cols {
            running += grid[i][j];
            s[i + 1][j + 1] = s[i][j + 1] + running;
        }
    }
    queries
        .iter()
        .map(|&(r1, c1, r2, c2)| s[r2 + 1][c2 + 1] - s[r1][c2 + 1] - s[r2 + 1][c1] + s[r1][c1])
        .collect()
}
```

</details>

The build uses an equivalent form: the row's own running sum plus the corner sum of the row above, which avoids one
subtraction per cell.

#### What it costs
`O(R · C)` to build, `O(1)` per query, `O(R · C)` memory. Cell-by-cell sums are `O(R · C)` per query.

#### Pitfalls
- Adding the `+ S[r1][c1]` term with the wrong sign, or forgetting it.
- Mixing the shifted indices of `S` with the unshifted indices of `grid`.
- Building `S` without the zero row and column, then special-casing `r1 = 0` or `c1 = 0`.

#### Follow-ups
- The rectangle of size `h × w` with the largest total: slide over every top-left corner, `O(1)` each.
- The largest-sum rectangle of any size: fix a pair of rows and run Kadane's algorithm on column sums, `O(R² · C)`.
