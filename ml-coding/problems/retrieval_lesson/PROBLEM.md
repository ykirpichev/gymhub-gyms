# Lesson: from a query to a ranked list

Search, recommendation and RAG share a shape: cheap stages cut millions of items to hundreds, and expensive stages reorder them.

```mermaid
flowchart TB
  Q["query"] --> R1["keyword search (BM25)"]
  Q --> R2["vector search (approximate)"]
  R1 --> F["fusion (RRF)"]
  R2 --> F
  F --> RR["reranker"]
  RR --> D["diversify (MMR)"]
  D --> OUT["top results"]
```

This program shows why the order of equal scores must be defined, and what an approximate index gives up.

```python
import numpy as np

a = [(0.9, "d7"), (0.8, "d2")]
b = [(0.9, "d1"), (0.8, "d5")]
for shards in (a + b, b + a):  # whichever shard answers first
    by_score = sorted(shards, key=lambda s: -s[0])
    by_both = sorted(shards, key=lambda s: (-s[0], s[1]))
    print([d for _, d in by_score[:2]], [d for _, d in by_both[:2]])

rng = np.random.default_rng(0)
items, query = rng.normal(size=(5000, 16)), rng.normal(size=16)
centers = items[:50]
cell = ((items[:, None] - centers) ** 2).sum(-1).argmin(1)
distance = ((items - query) ** 2).sum(1)
exact = set(np.argsort(distance)[:10])
nearest_cells = np.argsort(((centers - query) ** 2).sum(1))
for nprobe in (1, 5, 20):
    seen = np.flatnonzero(np.isin(cell, nearest_cells[:nprobe]))
    found = set(seen[np.argsort(distance[seen])[:10]])
    print(f"nprobe {nprobe}: scanned {len(seen)}, recall@10 {len(found & exact) / 10}")
```

The program prints:

```text
['d7', 'd1'] ['d1', 'd7']
['d1', 'd7'] ['d1', 'd7']
nprobe 1: scanned 112, recall@10 0.1
nprobe 5: scanned 883, recall@10 0.7
nprobe 20: scanned 2475, recall@10 1.0
```

Sorting by score alone keeps arrival order for ties, so the page changes between two identical requests. An id as a second key fixes it. In the index, probing more cells costs more scans and finds more of the true neighbours.

##### Keyword search: BM25

$$\text{score}(D, Q) = \sum_{t \in Q} \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b \frac{|D|}{\text{avgdl}}\right)}$$

`N` is the number of documents, `n_t` how many contain `t`, and `f(t, D)` the count in `D`. Compared with TF-IDF, repeated terms saturate (`k1`) and long documents are discounted (`b`). It is hard to beat on names, codes and rare words.

##### Vector search

Exact search is one matrix product, which is fine up to about a million vectors. Beyond that, indexes trade recall for speed.

| Index | Idea | Turning the knob up |
|---|---|---|
| IVF | cluster the items, search the nearest cells | more `nprobe`: more items scanned, higher recall |
| PQ | cut vectors into `m` parts, store one code per part, add up `m` table lookups | more `m`: longer codes, smaller error |
| HNSW | walk a layered graph of neighbours | more `efSearch`: a wider beam, higher recall |

Report recall@k together with the latency at which it was measured.

##### Fusing and diversifying

BM25 scores and cosines have different scales. **Reciprocal rank fusion** adds `1 / (k + rank)` over the lists, usually with `k = 60`. **MMR** picks the item with the largest `lam * relevance - (1 - lam) * similarity to what is already picked`, so that ten copies of one page do not fill the results.

##### Training the encoder

A two-tower model learns from a batch of matching pairs: row `i` of `Q @ D.T / tau` should peak at column `i`, and the other items are negatives. Popular items appear as negatives more often and are pushed down unfairly. The **logQ correction** subtracts the log of each item's sampling probability from its column.

##### Where to go next
- *The Probabilistic Relevance Framework* (Robertson and Zaragoza) for BM25.
- *Product Quantization for Nearest Neighbor Search* (Jégou et al.) and the FAISS wiki.
- The [ML system design course](#/gym/ml-system-design) designs these systems end to end.
