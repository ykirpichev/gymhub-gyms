#### The idea
**MinHash** (Broder, 1997) turns sets into short signatures whose agreement rate is their Jaccard similarity; **LSH
banding** turns "find all similar pairs" into hashing. This is the classic near-duplicate filter for web crawls and
language-model pretraining corpora (for example the MinHash dedup in many open pretraining pipelines).

| `b` × `r` | threshold `(1/b)^(1/r)` | candidate if `J = 0.8` | if `J = 0.3` |
| --------- | ----------------------- | ---------------------- | ------------ |
| 8 × 4     | 0.59                    | 0.98                   | 0.06         |
| 16 × 4    | 0.50                    | 1.00                   | 0.12         |
| 4 × 8     | 0.84                    | 0.49                   | 0.00         |

```mermaid
flowchart LR
  D["documents"] --> S["k min-hashes each"]
  S --> B["b bands of r"]
  B --> H["bucket by band"]
  H --> C["candidate pairs"]
  C --> V["verify: agreement ≥ min_agree"]
```

#### A solution
```python
MASK = (1 << 64) - 1


def mix64(x):
    """splitmix64's finaliser: a fixed 64-bit hash of a non-negative integer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def solve(docs, b, r, min_agree):
    k = b * r
    salts = [mix64(i) for i in range(k)]
    sigs = []
    for doc in docs:
        hs = [mix64(t) for t in set(doc)]
        sigs.append([min(h ^ s for h in hs) for s in salts])       # one min-hash per salt
    candidates = set()
    for band in range(b):
        buckets = {}
        for d, sig in enumerate(sigs):
            buckets.setdefault(tuple(sig[band * r:(band + 1) * r]), []).append(d)
        for docs_in in buckets.values():                            # same band: a candidate pair
            for i in range(len(docs_in)):
                for j in range(i + 1, len(docs_in)):
                    candidates.add((docs_in[i], docs_in[j]))
    out = []
    for a, c in sorted(candidates):
        if sum(x == y for x, y in zip(sigs[a], sigs[c])) >= min_agree:
            out.append([a, c])
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<vector<int>> solve(vector<vector<long long>>& docs, int b, int r, int min_agree) {
    int n = docs.size(), k = b * r;
    vector<uint64_t> salt(k);
    for (int i = 0; i < k; ++i) salt[i] = mix64(i);
    vector<vector<uint64_t>> sig(n, vector<uint64_t>(k, UINT64_MAX));
    for (int d = 0; d < n; ++d) {
        vector<long long> toks = docs[d];
        sort(toks.begin(), toks.end());
        toks.erase(unique(toks.begin(), toks.end()), toks.end());
        for (long long t : toks) {
            uint64_t h = mix64((uint64_t)t);
            for (int i = 0; i < k; ++i) sig[d][i] = min(sig[d][i], h ^ salt[i]);
        }
    }
    vector<pair<int, int>> cand;
    vector<int> order(n);
    for (int band = 0; band < b; ++band) {
        for (int d = 0; d < n; ++d) order[d] = d;
        auto key_less = [&](int x, int y) {
            return lexicographical_compare(sig[x].begin() + band * r, sig[x].begin() + (band + 1) * r,
                                           sig[y].begin() + band * r, sig[y].begin() + (band + 1) * r);
        };
        sort(order.begin(), order.end(), [&](int x, int y) { return key_less(x, y) || (!key_less(y, x) && x < y); });
        for (int s = 0; s < n;) {
            int e = s + 1;
            while (e < n && !key_less(order[s], order[e])) ++e;
            for (int x = s; x < e; ++x)
                for (int y = x + 1; y < e; ++y) cand.push_back({order[x], order[y]});
            s = e;
        }
    }
    sort(cand.begin(), cand.end());
    cand.erase(unique(cand.begin(), cand.end()), cand.end());
    vector<vector<int>> out;
    for (auto [a, c] : cand) {
        int agree = 0;
        for (int i = 0; i < k; ++i) agree += sig[a][i] == sig[c][i];
        if (agree >= min_agree) out.push_back({a, c});
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::{BTreeSet, HashMap};

fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(docs: Vec<Vec<u64>>, b: usize, r: usize, min_agree: usize) -> Vec<Vec<usize>> {
    let k = b * r;
    let salts: Vec<u64> = (0..k as u64).map(mix64).collect();
    let sigs: Vec<Vec<u64>> = docs
        .iter()
        .map(|doc| {
            let mut toks = doc.clone();
            toks.sort_unstable();
            toks.dedup();
            let hs: Vec<u64> = toks.into_iter().map(mix64).collect();
            salts.iter().map(|&s| hs.iter().map(|&h| h ^ s).min().unwrap()).collect()
        })
        .collect();
    let mut cand: BTreeSet<(usize, usize)> = BTreeSet::new();
    for band in 0..b {
        let mut buckets: HashMap<&[u64], Vec<usize>> = HashMap::new();
        for (d, sig) in sigs.iter().enumerate() {
            buckets.entry(&sig[band * r..(band + 1) * r]).or_insert_with(Vec::new).push(d);
        }
        for group in buckets.values() {
            for x in 0..group.len() {
                for y in x + 1..group.len() {
                    cand.insert((group[x], group[y]));
                }
            }
        }
    }
    cand.into_iter()
        .filter(|&(a, c)| sigs[a].iter().zip(&sigs[c]).filter(|(x, y)| x == y).count() >= min_agree)
        .map(|(a, c)| vec![a, c])
        .collect()
}
```

</details>

#### What it costs
Signatures cost `O(total tokens · k)`; banding `O(n·b)` plus the candidate pairs; verification `O(k)` per candidate.
Real pipelines use one hash and `k` cheap permutations (as the salts here), or **one-permutation hashing** with
densification, to make signatures `O(tokens)`.

#### Pitfalls
- Treating a document as a list: duplicates of a token change nothing in a set, and here they must not change the signature.
- Pairing all documents of a bucket across different bands: a band only matches the same band of another document.
- Signed 64-bit comparisons in C++ or Rust when taking minima: compare as unsigned.
