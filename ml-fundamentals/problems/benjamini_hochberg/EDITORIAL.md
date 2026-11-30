#### Approach

Sort, scan the ranks, remember the largest rank under the line `k · q / m`, and reject everything up to it. The
"largest `k`" matters: a p-value may be above its own line and still be rejected because a later one is under its
line (the step-up rule). The fourth test has that case: the second-smallest p-value, 0.03, is above `2 · 0.05 / 3`,
but the largest, 0.04, is under `3 · 0.05 / 3`.

#### When to use which correction

Bonferroni (`α / m` each) protects against even one false positive: use it when a single false claim is costly.
Benjamini-Hochberg allows a controlled share of false discoveries and keeps much more power: use it for screening
(which of 200 features, segments or variants deserve a follow-up).

**Interview focus:** FWER versus FDR, and the step-up rule.
