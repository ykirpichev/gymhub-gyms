#### Approach

A one-sided two-proportion z-test with a minimum sample. One-sided, because a canary that is *better* is promoted
either way; the decision only needs to detect harm.

#### What makes a canary analysis trustworthy

- Compare the canary with a baseline over the **same time window** and traffic slice, not with last week.
- Gate on several signals: error and timeout rates, latency percentiles, and for a model, the distribution of its
  predictions (mean score, share of positive decisions) and any fast business proxy.
- `min_n` avoids deciding on noise; repeated checks over time need a stricter `z_crit` or a sequential test, or the
  canary will be rolled back by chance often.

#### In a design

Saying "canary at 1% with automatic rollback on error rate, latency and prediction-distribution guardrails, with the
previous model kept warm" in one sentence covers what interviewers look for in the launch section.
