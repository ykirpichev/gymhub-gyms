#### Approach

Each stage is a sort with an explicit tie-breaker, and the re-ranker is a greedy pass with a counter per creator. The
code is short; the design content is in the order and the boundaries between stages.

#### How it maps to production

- Retrieval here is exact; at scale it is an ANN index over item vectors and several retrievers merged.
- The "ranker" is a value model with two terms; production rankers predict several engagement heads and combine them
  with weights tuned online.
- The creator cap is one of many rules (seen filtering, policy filters, diversity, freshness quotas). Each costs some
  predicted engagement, so each must justify itself in an A/B test, typically on long-term metrics such as retention or
  creator-side health.

#### Why offline NDCG cannot tune freshness

Logged data come from the old system, which rarely showed fresh items, so offline metrics undervalue them (the
feedback loop). Tune exploration and freshness weights online, or with off-policy estimates that correct for the old
policy's propensities.
