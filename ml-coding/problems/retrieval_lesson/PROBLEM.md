# Lesson: from a query to a ranked list

**Interview warm-up**

Two shards return documents with equal scores. The service concatenates whichever shard responds first, then uses a stable sort by score alone. What order does a stable sort preserve when scores tie?

Retrieval-augmented generation, web search, ads and feed recommendation all share one architecture: a cheap stage
that narrows millions of items to hundreds, then more expensive stages that reorder them.

```mermaid
flowchart TB
  Q["query or user"] --> R1["sparse retrieval (BM25)"]
  Q --> R2["dense retrieval (ANN over embeddings)"]
  R1 --> F["fusion (RRF)"]
  R2 --> F
  F --> RR["reranker (cross-encoder or ranking model)"]
  RR --> D["diversify / business rules (MMR)"]
  D --> OUT["top results"]
```

##### Sparse retrieval: BM25

BM25 scores a document `D` for a query `Q` as a sum over the query terms:

$$\text{score}(D, Q) = \sum_{t \in Q} \text{idf}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b \frac{|D|}{\text{avgdl}}\right)}$$

with $\text{idf}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$, where `N` is the number of documents, `n_t`
the number that contain `t`, `f(t, D)` the count of `t` in `D`, and typically `k1 = 1.2`, `b = 0.75`. Compared with
TF-IDF it **saturates** the term frequency (the tenth occurrence adds little) and **normalizes length** (`b`). It is
hard to beat on exact terms: names, codes, rare words. That is why hybrid search keeps it next to embeddings.

##### Dense retrieval and approximate search

An encoder maps queries and items into one vector space, and relevance is a dot product or cosine. Exact search is a
matrix-vector product over every item: fine for a million, too slow for a billion. Approximate nearest neighbour
indexes trade a little recall for orders of magnitude of speed:

- **IVF** (inverted file): cluster the items with k-means into `nlist` cells. At query time, find the `nprobe` closest
  centroids and search only their cells. `nprobe` is the recall/speed knob.
- **PQ** (product quantization): split each vector into `m` sub-vectors and replace each by the id of the nearest of
  256 sub-centroids: one byte per sub-vector, so a 768-dimensional float vector (3 KB) becomes `m = 96` bytes. The
  distance from a query is approximated by a sum of `m` table lookups (**asymmetric distance computation**: the query
  is not quantized, only the items).
- **HNSW**: a layered proximity graph walked greedily from an entry point. Excellent recall at low latency, but the
  graph lives in memory and is costly to update. `efSearch` is its knob.

Measure an ANN index by **recall@k**: the share of the true top-k it returns, at a given latency.

##### Fusing and diversifying

Scores from BM25 and a dense model live on different scales, so adding them is meaningless without calibration.
**Reciprocal rank fusion** uses only ranks: $\text{RRF}(d) = \sum_{\text{lists}} 1 / (k + \text{rank}(d))$ with
`k = 60`. It is robust and needs no tuning.

The best ten results are often ten near-duplicates. **Maximal marginal relevance** picks greedily the item maximizing
$\lambda \cdot \text{rel}(d) - (1 - \lambda) \max_{s \in S} \text{sim}(d, s)$: relevant, but unlike what is
already selected.

##### Training a two-tower model

A two-tower (dual encoder) model embeds queries and items separately so items can be indexed offline. It is trained
with a softmax over a batch: for `B` pairs `(q_i, d_i)`, the logits are `S = Q D^T / τ` and the loss is the
cross-entropy of each row with its diagonal entry. Every other item in the batch is a free **negative**. Larger batches
mean more negatives, which is why contrastive training likes huge batches.

In-batch negatives are sampled by popularity (popular items appear in many pairs), so the model learns to *demote*
popular items. The **logQ correction** subtracts the log of each item's sampling probability from its logit, turning
the batch softmax into an estimate of the full softmax over the catalog. Hard negatives (items that look relevant but
are not) teach finer distinctions, and false negatives among them are the usual source of label noise.

##### Where to go next
- *Okapi BM25* in Robertson and Zaragoza's *The Probabilistic Relevance Framework*; *Product Quantization for Nearest
  Neighbor Search* (Jégou et al.); the FAISS wiki for IVF and PQ in practice.
- *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* (Yi et al.) for the logQ correction.
- The ML system design course designs these systems end to end.
