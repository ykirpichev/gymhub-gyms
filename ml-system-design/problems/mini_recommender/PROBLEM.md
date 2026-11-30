# A two-stage recommender, end to end

Write `solve(user, items, creators, ages, seen, n_retrieve, w, n_final, max_per_creator)`, a whole funnel in
miniature.

- `user`: a user embedding (`d` floats); `items`: `N` item embeddings; `creators[i]`: item `i`'s creator id;
  `ages[i]`: its age in hours; `seen`: a list of item indices the user has already seen.
1. **Retrieve**: drop seen items; take the `n_retrieve` items with the highest `dot(user, items[i])` (ties: lower
   index first).
2. **Rank** the retrieved items by `w[0] * dot + w[1] / (1 + ages[i])` (a relevance term and a freshness term),
   highest first (ties: lower index first).
3. **Re-rank**: walk the ranked list and keep an item unless its creator already has `max_per_creator` kept items;
   stop at `n_final` items.

Return the kept item indices in order.

```
user = [1, 0]; items = [[0.9, 0], [0.8, 0], [0.7, 0], [0.1, 0]]
creators = ["a", "a", "b", "c"]; ages = [100, 0, 50, 0]
solve(user, items, creators, ages, [], 3, [1.0, 0.0], 2, 1) -> [0, 2]
```

Retrieval keeps items 0, 1, 2. Ranking by relevance alone orders them 0, 1, 2. Item 1 is dropped because creator `a`
already has one item.

#### What interviewers look for

- The stages in the right order, each with a reason: cheap recall first, expensive precision next, rules last.
- Seen-item filtering before retrieval spends its budget.
- Knowing that the re-ranking rules can reduce the ranker's metric and must be justified by an online metric.

#### Follow-ups

- Where would you add exploration for new items in this pipeline?
- The freshness weight is tuned offline to maximise NDCG. Why might that be the wrong way to tune it?
