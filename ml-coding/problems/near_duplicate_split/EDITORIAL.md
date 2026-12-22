#### Approach

An inverted index maps each shingle to the earlier documents that contain it. Walking the lists of a new document's shingles and counting document ids gives the exact intersection size with every earlier document that shares anything. All other pairs have similarity 0 and are never touched.

Union-find merges linked documents. With the smaller root always kept as parent, the root of a group is its smallest index. The split then moves whole groups.

#### A solution

```python
import math
from collections import Counter, defaultdict


def shingles(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < 3:
        return {tuple(words)}
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def solve(docs: list[str], threshold: float, test_fraction: float) -> tuple[list[int], list[int]]:
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, ...], list[int]] = defaultdict(list)
    sizes: list[int] = []
    for i, text in enumerate(docs):
        mine = shingles(text)
        shared = Counter(j for s in mine for j in seen[s])
        for j, common in shared.items():
            if common / (len(mine) + sizes[j] - common) >= threshold:
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)
        for s in mine:
            seen[s].append(i)
        sizes.append(len(mine))

    groups = [find(i) for i in range(len(docs))]
    members: dict[int, list[int]] = defaultdict(list)
    for i, root in enumerate(groups):
        members[root].append(i)
    room = math.floor(test_fraction * len(docs))
    test: list[int] = []
    for root in sorted(members, key=lambda r: (-len(members[r]), r)):
        if len(test) + len(members[root]) <= room:
            test += members[root]
    return groups, sorted(test)
```

#### What it costs

Building the index is linear in the number of words. Pair counting costs the sum over shingles of `c²`, where `c` is how many documents contain the shingle. That is tiny when documents are mostly unrelated and quadratic when one shingle is everywhere.

#### Pitfalls

- Using a list of shingles instead of a set. Repeated phrases then count twice and similarity can exceed 1.
- Comparing only against group representatives. B may be close to C while A, the representative, is not.
- Filling the test set one document at a time and cutting a group in half at the boundary.
- Stopping at the first group that does not fit. A smaller one may still fit.

#### Follow-up answers

- **Shared footer.** Its shingle lists hold every document, so the counting becomes quadratic. Drop shingles found in more than, say, 1% of documents, or strip boilerplate first. Both change the similarity slightly, so say so in the data card.
- **A billion documents.** Use MinHash: keep, for example, 128 hash minima per document, cut them into bands, and compare only documents that agree on a whole band. The chance of a match rises steeply around a similarity you choose with the band size.
- **Chaining.** With a low threshold, templates can chain into one giant group that no split can place. Look at the largest groups before training, and raise the threshold or cluster with a rule that needs similarity to several members.
