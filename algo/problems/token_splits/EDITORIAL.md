#### The idea
Backtracking from position `i`: try each piece that matches the text at `i`, then solve the rest from `i + len(piece)`.
The recursion tree can be exponential even when the answer is empty: in `"aaaa…ab"` with pieces `a`, `aa`, `aaa`,
every way of writing the `a`s is a separate path, and each ends at the `b` that no piece matches.

The fix is to notice that the result depends only on `i`. Memoizing `split(i)` turns the tree into a DAG with at most
`n + 1` nodes; dead ends cost `O(1)` after their first visit. The remaining work is proportional to the size of the
output, which is unavoidable when the output is the list itself.

#### A solution
```python
from functools import lru_cache


def solve(text, vocab):
    pieces = sorted(set(vocab))
    n = len(text)

    @lru_cache(maxsize=None)
    def split(i):
        if i == n:
            return [[]]
        out = []
        for p in pieces:
            if text.startswith(p, i):
                for rest in split(i + len(p)):
                    out.append([p] + rest)
        return out

    return sorted(" ".join(parts) for parts in split(0))
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Memoized backtracking: splits[i] = every segmentation of text[i:], built once per position.
vector<string> solve(string& text, vector<string>& vocab) {
    vector<string> pieces(vocab);
    sort(pieces.begin(), pieces.end());
    pieces.erase(unique(pieces.begin(), pieces.end()), pieces.end());
    int n = text.size();
    vector<vector<string>> splits(n + 1);
    splits[n] = {""};
    for (int i = n - 1; i >= 0; --i)
        for (auto& p : pieces)
            if (text.compare(i, p.size(), p) == 0 && i + (int)p.size() <= n)
                for (auto& rest : splits[i + p.size()]) splits[i].push_back(rest.empty() ? p : p + " " + rest);
    vector<string> out = splits[0];
    sort(out.begin(), out.end());
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Memoized backtracking: splits[i] = every segmentation of text[i..], built once per position.
pub fn solve(text: String, vocab: Vec<String>) -> Vec<String> {
    let mut pieces = vocab;
    pieces.sort_unstable();
    pieces.dedup();
    let n = text.len();
    let mut splits: Vec<Vec<String>> = vec![Vec::new(); n + 1];
    splits[n].push(String::new());
    for i in (0..n).rev() {
        let mut here = Vec::new();
        for p in &pieces {
            if text[i..].starts_with(p.as_str()) {
                for rest in &splits[i + p.len()] {
                    here.push(if rest.is_empty() { p.clone() } else { format!("{} {}", p, rest) });
                }
            }
        }
        splits[i] = here;
    }
    let mut out = std::mem::take(&mut splits[0]);
    out.sort_unstable();
    out
}
```

</details>

#### What it costs
`O(n · |vocab| · L)` to find matches (`L` the longest piece), plus the size of the output. Without memoization, the
cost is the number of root-to-leaf paths, exponential in `n`. A trie over the vocabulary finds the matching pieces at
each position in `O(L)` instead of trying every piece.

#### Pitfalls
- Not deduplicating the vocabulary, which produces the same segmentation twice.
- Returning `[]` for the end of the text instead of `[[]]`: then no segmentation is ever completed.
- Sorting the lists of pieces instead of the joined strings: the required order is by the string with spaces.

#### Follow-ups
- Only whether a segmentation exists, or how many there are: the same recursion returns a boolean or a count, which is
  the classic dynamic program and runs in `O(n · |vocab|)` even when the count is astronomical.
- The segmentation with the fewest pieces, or the highest total score of pieces: that is what a unigram tokenizer does,
  with the Viterbi algorithm.
