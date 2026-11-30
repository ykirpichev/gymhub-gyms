# Lesson: search ranking and the ad auction

Search and ads are the two funnels where ML meets money most directly. Search ranks documents for a query; ads rank
paid candidates and also set their **price**. Both share the retrieval → ranking → re-ranking shape, and both are
judged by different metrics than a feed.

##### Lexical retrieval: the inverted index and BM25

An inverted index maps each term to the list of documents containing it. BM25 scores a document $D$ for a query $Q$:

$$\text{BM25}(D, Q) = \sum_{t \in Q} \text{idf}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}$$

with $\text{idf}(t) = \ln\!\left(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\right)$, $N$ documents and $n_t$ containing $t$.
Two ideas are packed in: term frequency **saturates** ($k_1$, usually 1.2 to 2), so the tenth "cheap" adds little;
and long documents are **normalised** ($b$, usually 0.75). BM25 is still the strongest cheap baseline, catches exact
matches (part numbers, names) that embeddings miss, and is fused with vector retrieval in hybrid search.

##### Learning to rank

| family | loss on | example | weakness |
|---|---|---|---|
| pointwise | each (query, doc) label | regression or log loss on relevance | ignores that only order matters |
| pairwise | pairs with different labels | RankNet: log loss on $\sigma(s_i - s_j)$ | every pair counts the same, top or bottom |
| listwise | the whole list | LambdaRank / LambdaMART, softmax losses | more complex |

**LambdaRank** keeps the pairwise gradient but scales each pair by how much the metric would change if the two
documents swapped places, $|\Delta \text{NDCG}_{ij}|$. A wrong order at ranks 1 and 2 gets a large push; at ranks 40
and 41, almost none. LambdaMART is the same "lambda" gradient fed into gradient-boosted trees, and it remained the
standard production ranker for a decade. Labels come from human judgments (graded relevance 0 to 4) or from
engagement (purchase > add to cart > click > skip), debiased for position.

##### The ad auction

Each ad has a bid (per click) and a predicted click-through rate. The platform ranks by expected value per
impression, the **eCPM** (effective cost per thousand impressions):

$$\text{eCPM} = \text{bid} \times \text{pCTR} \times 1000$$

often with a quality term added. In a **generalised second-price** (GSP) auction, the ad in slot $i$ pays per click
the least it could have bid and kept its slot:

$$\text{price}_i = \max\!\left(\text{reserve},\ \frac{\text{bid}_{i+1} \cdot \text{pCTR}_{i+1}}{\text{pCTR}_i}\right)$$

```mermaid
flowchart LR
  R["request: user, page, slots"] --> T["targeting: eligible ads"]
  T --> P["pCTR / pCVR model"]
  P --> A["auction: rank by bid x pCTR, GSP prices"]
  A --> S["serve ads, log impressions"]
  S --> F["clicks, conversions (delayed)"]
  F --> P
  A --> B["budget pacing per campaign"]
  B --> T
```

The price depends on the **ratio** of predicted CTRs, and the ranking multiplies pCTR by money. A model that is 20%
over-confident for one advertiser takes revenue from others and charges the wrong prices. So ads models are judged by
**calibration** as much as by ranking:

- **calibration ratio**: sum of predictions / sum of clicks, overall and per bucket, should be close to 1;
- **normalised entropy (NE)**: the model's log loss divided by the log loss of always predicting the average CTR
  $p$, i.e. $-p\ln p - (1-p)\ln(1-p)$. NE below 1 means the model beats the base rate; lower is better, and it is
  comparable across days with different base CTRs.

Training data are rare positives over huge sparse features: negative downsampling (with the correction from the
"Data, labels and features" track), hashed or embedded ids, crosses, and very frequent retraining. Conversions arrive
hours or days after the click (**delayed feedback**), so the newest data are full of false negatives unless the model
accounts for the delay.

##### Budget pacing

An advertiser with a daily budget wants it spent evenly through the day, not gone by 9 AM. **Pacing** controls the
share of eligible auctions a campaign enters (throttling) or scales its bid (bid shading). The simplest controller
re-plans every interval: participate with probability `remaining budget / remaining forecast spend`, capped at 1. It
self-corrects when the forecast is wrong, which is what the pacing exercise below simulates.

##### Where to go next
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009).
- Burges, *From RankNet to LambdaRank to LambdaMART: An Overview* (Microsoft Research, 2010).
- Edelman, Ostrovsky, Schwarz, *Internet Advertising and the Generalized Second-Price Auction* (2007).
- He et al., *Practical Lessons from Predicting Clicks on Ads at Facebook* (2014), for normalised entropy.
- Agarwal et al., *Budget Pacing for Targeted Online Advertisements at LinkedIn* (KDD 2014).
