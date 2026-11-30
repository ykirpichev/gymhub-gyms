#### Approach

Sort, compare each p-value with its rank's threshold, and remember the largest rank that passes. Everything up to
that rank is rejected. The "step-up" nature, where a later pass rescues earlier failures, is the part people get wrong.

#### What it controls

Bonferroni (`p ≤ α/m`) controls the probability of **any** false positive; with 50 metrics it demands `p ≤ 0.001` and
misses real effects. BH controls the expected **share** of false positives among the rejections, which is what a
team scanning many metrics or segments actually cares about. It assumes independent or positively correlated tests,
which holds well enough for most product metrics.

#### In practice

Pre-register one primary metric and judge the launch on it; apply BH to the secondary metrics and segment breakdowns
so the "significant" ones are worth a follow-up.
