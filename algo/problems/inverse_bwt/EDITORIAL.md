#### The idea
The BWT is reversible because of the **LF mapping**, which pairs each character of the last column with its copy in
the first column by occurrence number. Following it from the `$` row reads the text backwards in `O(n)` time, with no
rotation table at all. Why bother: the last column groups characters that precede similar contexts, so it is full of
runs (`annb$aa` already shows it); move-to-front plus Huffman then compresses it well, which is how bzip2 works.
The same mapping, run on a pattern instead of a whole text, is backward search in an FM-index, the core of DNA read
aligners.

```mermaid
flowchart LR
    A["row 0: $..., last char = text end"] -->|"LF"| B["row of that char"]
    B -->|"LF"| C["..."]
    C --> D["read backwards, reverse"]
```

#### A solution
```python
def solve(last):
    n = len(last)
    counts = {}
    rank = [0] * n                        # occurrences of last[i] before position i
    for i, c in enumerate(last):
        rank[i] = counts.get(c, 0)
        counts[c] = rank[i] + 1
    first, total = {}, 0                  # first row of each character in the sorted first column
    for c in sorted(counts):
        first[c] = total
        total += counts[c]
    out = []
    row = 0                               # the row that starts with "$"
    for _ in range(n - 1):
        c = last[row]
        out.append(c)
        row = first[c] + rank[row]        # LF mapping
    return "".join(reversed(out))
```

<details><summary>The same in C++</summary>

```cpp
#include <string>
#include <vector>
using namespace std;

// LF mapping: row -> first[c] + (number of c above row in the last column). Walk from row 0, then reverse.
string solve(string& last) {
    int n = last.size();
    vector<int> count(256, 0), rank(n);
    for (int i = 0; i < n; ++i) rank[i] = count[(unsigned char)last[i]]++;
    vector<int> first(256, 0);
    for (int c = 0, total = 0; c < 256; ++c) first[c] = total, total += count[c];
    string out(n - 1, ' ');
    int row = 0;
    for (int k = n - 2; k >= 0; --k) {
        unsigned char c = last[row];
        out[k] = c;
        row = first[c] + rank[row];
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// LF mapping: row -> first[c] + (number of c above row in the last column). Walk from row 0, then reverse.
pub fn solve(last: String) -> String {
    let bytes = last.as_bytes();
    let n = bytes.len();
    let mut count = [0usize; 256];
    let mut rank = vec![0usize; n];
    for (i, &c) in bytes.iter().enumerate() {
        rank[i] = count[c as usize];
        count[c as usize] += 1;
    }
    let mut first = [0usize; 256];
    let mut total = 0;
    for c in 0..256 {
        first[c] = total;
        total += count[c];
    }
    let mut out = vec![0u8; n - 1];
    let mut row = 0;
    for k in (0..n - 1).rev() {
        let c = bytes[row];
        out[k] = c;
        row = first[c as usize] + rank[row];
    }
    String::from_utf8(out).unwrap()
}
```

</details>

#### What it costs
`O(n + σ log σ)` time for an alphabet of `σ` characters and `O(n)` memory. The forward transform needs a suffix array
(the suffix-array exercise in the string indexes deep dive): sorting rotations of a text ending in a unique smallest
`$` is the same as sorting its suffixes.

#### Pitfalls
- Building and sorting all rotations: `O(n² log n)`.
- Starting from the row containing `$` in the last column instead of the row starting with `$` (row 0).
- Forgetting that equal characters keep their relative order between the columns.
