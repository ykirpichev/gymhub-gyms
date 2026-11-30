# Lesson: inside a large recommender

The "Retrieval and ranking" track drew the funnel. A senior interviewer will pick one box and ask you to open it:
"how is the retrieval model trained?", "your index has a billion vectors, what does it look like?", "how do you combine
click and watch-time predictions?", "clicks are biased, how do you learn from them anyway?". This lesson opens each box.

##### Training retrieval: a softmax over the catalogue

A two-tower model wants $P(\text{item} \mid \text{user}) = \frac{e^{s(u, i)}}{\sum_{j} e^{s(u, j)}}$ with
$s(u, i) = u \cdot v_i / \tau$. The sum runs over the whole catalogue, which is far too large, so training samples
negatives. The cheapest sample is the batch itself: every other positive item in the batch is a negative for this
user (**in-batch negatives**).

The catch: an item appears in batches in proportion to its popularity $q_j$. Popular items are pushed down as
negatives far more often than rare ones, so the model learns "unpopular is good". The **logQ correction** (Yi et al.,
2019) subtracts the log of each item's sampling probability from its logit before the softmax:

$$s'(u, j) = \frac{u \cdot v_j}{\tau} - \log q_j$$

so the sampled softmax becomes an unbiased estimate of the full one. Two more knobs matter in practice: the
temperature $\tau$ (small values sharpen the softmax and emphasise hard negatives), and **mixed negatives**, a few
uniformly sampled items added to the batch so that the long tail is seen as negatives at all.

```mermaid
flowchart LR
  B["batch of B (user, item) pairs"] --> S["B x B score matrix u_i · v_j / tau"]
  S --> C["subtract log q_j per column"]
  C --> L["softmax cross-entropy, diagonal is the label"]
```

##### The index: IVF, PQ and HNSW

| index | how it searches | memory per vector | knobs |
|---|---|---|---|
| flat | every vector | `d × 4` bytes | none: exact |
| IVF | k-means into `nlist` cells; search only the `nprobe` cells nearest the query | as stored | `nlist`, `nprobe` |
| PQ | split the vector into `m` sub-vectors, store each as a 1-byte code into a 256-entry codebook | `m` bytes | `m`, bits per code |
| IVF-PQ | IVF cells holding PQ codes; re-rank the best few hundred with full vectors | `m` bytes + ids | all of the above |
| HNSW | greedy walk on a layered proximity graph | vectors + ~`2M × 4` bytes of links | `M`, `efSearch` |

<figure class="diagram"><svg viewBox="0 0 640 210" width="640" role="img" aria-label="IVF search probes only the cells nearest the query">
<rect x="20" y="20" width="180" height="80" class="d-box"/>
<rect x="210" y="20" width="180" height="80" class="d-a"/>
<rect x="400" y="20" width="180" height="80" class="d-box"/>
<rect x="20" y="110" width="180" height="80" class="d-a"/>
<rect x="210" y="110" width="180" height="80" class="d-box"/>
<rect x="400" y="110" width="180" height="80" class="d-box"/>
<circle cx="225" cy="88" r="7" class="d-c"/>
<text x="110" y="64" class="d-text" text-anchor="middle">cell 0</text>
<text x="300" y="64" class="d-text" text-anchor="middle">cell 1: probed</text>
<text x="490" y="64" class="d-text" text-anchor="middle">cell 2</text>
<text x="110" y="154" class="d-text" text-anchor="middle">cell 3: probed</text>
<text x="300" y="154" class="d-text" text-anchor="middle">cell 4</text>
<text x="490" y="154" class="d-text" text-anchor="middle">cell 5</text>
<text x="237" y="92" class="d-muted">query</text>
</svg>
<figcaption>With nprobe = 2 the search scores only the vectors in the two cells whose centroids are nearest the query. A true neighbour sitting just across a border, in cell 0 or 4, is missed: that is IVF's recall loss, and raising nprobe buys it back.</figcaption></figure>

Rules of thumb: `nlist` near $\sqrt{N}$ to ${4\sqrt{N}}$, `nprobe` a few percent of `nlist`; PQ with `m = d/4` sub-vectors
keeps recall reasonable; HNSW gives the best recall per millisecond if the vectors fit in RAM. A billion vectors in
float32 at 128 dimensions is 512 GB, so at that scale it is IVF-PQ or a sharded index, and the final few hundred
candidates are re-scored exactly.

##### Embedding tables that do not fit

Rankers and retrievers learn an embedding per user id, item id, creator id and so on. Two billion ids at 64 dimensions
in FP16 is 256 GB, more than any one GPU. The tables are **sharded**: whole tables on different devices
(table-wise), or rows split by id (row-wise), with an all-to-all exchange in each step so every device gets the
rows its batch needs (the DLRM pattern). Other tools: the **hashing trick** (several ids share a row), mixed dimension
(rare ids get fewer dimensions), and evicting ids that have not been seen for weeks.

##### Multi-task rankers and the value model

A feed ranker predicts many things at once: click, like, share, comment, watch time, "not interested", report.
Sharing one bottom network helps sparse tasks borrow strength from dense ones, but tasks can fight. **Multi-gate
mixture of experts (MMoE)** gives each task its own soft mixture of shared experts. The product then combines the
heads into one score with a **value model**, for example

$$\text{score} = w_1\, p(\text{click}) + w_2\, E[\text{watch seconds}] + w_3\, p(\text{share}) - w_4\, p(\text{not interested})$$

The weights are a product decision, tuned by online experiments, not learnt by the ranker. Saying this out loud is
one of the clearest senior signals in the round.

##### Learning from biased clicks

Logged clicks mix relevance with **position**: the item in slot 1 is examined far more often than the item in slot 8.
Under the examination model, $P(\text{click}) = P(\text{examined} \mid \text{position}) \cdot P(\text{relevant})$. If
you know each position's examination probability (its **propensity**, estimated from a small randomised experiment
that swaps results), you can weight each click by ${1/\text{propensity}}$: **inverse propensity scoring** (IPS) gives an
unbiased estimate of relevance (Joachims et al., 2017). Small propensities make the estimate noisy, so they are
clipped from below, trading a little bias for much less variance.

##### Exploration

A recommender only learns about items it shows. Without exploration, new and niche items never earn the data that
would get them shown (the feedback loop). Standard tools:

- **epsilon-greedy**: a small share of slots goes to random or new items;
- **upper confidence bound (UCB)**: rank by the prediction plus a bonus that shrinks as an item gets impressions;
- **Thompson sampling**: rank by a draw from each item's posterior;
- a **boost for fresh items** with a guaranteed number of impressions.

Log the probability with which each item was shown, so future models can correct for the policy that collected the
data.

##### Where to go next
- Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* (RecSys 2019).
- Jégou, Douze, Schmid, *Product Quantization for Nearest Neighbor Search* (TPAMI 2011), and the Faiss wiki.
- Ma et al., *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* (KDD 2018).
- Joachims, Swaminathan, Schnabel, *Unbiased Learning-to-Rank with Biased Feedback* (WSDM 2017).
