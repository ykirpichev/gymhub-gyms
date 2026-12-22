# Staff a fraud queue

A payments team reviews the transactions a model flags. Choose the threshold from last month's labelled transactions.

- `scores[i]`, `fraud[i]` (0 or 1) and `amounts[i]` describe transaction `i`. Transactions with `score ≥ t` are reviewed.
- Every review costs `review_cost`. A reviewed fraud is stopped with probability `catch_rate`; otherwise its amount is lost. A fraud that isn't reviewed loses its full amount.
- The team can review at most `capacity` transactions per month.

Return `[threshold, expected_cost, reviewed]` for the lowest expected cost, where `threshold` is one of the scores, or `None` for reviewing nothing. On equal cost prefer fewer reviews. There can be 200,000 transactions.
