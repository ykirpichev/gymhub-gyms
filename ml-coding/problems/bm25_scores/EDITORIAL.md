#### Approach

Document frequencies first (one pass, a `set` per document so a term counts once per document), then the length
average, then each document's score as a sum over the query terms. With `f = 1` and `|D| = avgdl` the fraction is
exactly 1, so the first test's score is the idf, `ln(1 + 1.5 / 1.5) = ln 2`.

#### What the parameters do

`k1` sets how fast term frequency saturates: `f(k1+1)/(f+k1)` tends to `k1 + 1` however often the term appears.
`b` sets the length normalization: with `b = 0` a long document is not penalized, with `b = 1` the frequency is fully
divided by the relative length. In a real engine the inverted index stores, per term, the list of documents with
their frequencies, so a query only touches the documents that contain at least one of its terms.

**Interview focus:** idf, saturation and length normalization; why BM25 survives next to embeddings.

#### Worked solution

```python
import math
from collections import Counter


def solve(docs: list[list[str]], query: list[str], k1: float, b: float) -> list[float]:
    n = len(docs)
    if not n:
        return []
    avgdl = sum(len(d) for d in docs) / n
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in query:
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores
```
