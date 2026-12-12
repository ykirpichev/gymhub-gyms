#### Approach

One dictionary of scores, one pass over each list, one sort with the key `(-score, id)`. The constant `k` damps the
top ranks: with `k = 60`, ranks 1 and 2 score `1/61` and `1/62`, nearly equal, so a document that appears in several
lists beats one that is first in only one list. A small `k` makes first place matter much more.

RRF needs no score calibration, which is why it is the default way to combine BM25 and dense retrieval. A learned
fusion (a ranker that sees both scores as features) does better once you have labels.

**Interview focus:** why ranks instead of scores.

#### Worked solution

```python
def solve(lists: list[list[str]], k: int) -> list[str]:
    score: dict[str, float] = {}
    for ranking in lists:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))
```
