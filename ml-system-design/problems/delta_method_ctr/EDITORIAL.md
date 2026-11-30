#### Approach

The ratio of two means is a smooth function `f(μC, μV) = μC / μV`. A first-order Taylor expansion around the true
means gives the variance from the variances and covariance of the per-user numerator and denominator. Everything is a
user-level statistic, which matches the randomisation unit.

#### Why the naive version is wrong

The fourth test has one heavy user who supplies every click. The naive binomial standard error treats 190 views as
190 independent trials and reports a tight interval; the delta method sees that the whole result hangs on one user
and reports a much wider one. In real experiments heavy users dominate engagement, so the naive formula produces a
steady stream of false positives. When every user has exactly one view (the last test), the two agree up to the
`n − 1` divisor.

#### Beyond

For the relative lift `(ctr_T − ctr_C) / ctr_C`, apply the delta method again to the ratio of the two arms'
estimates (they are independent). Many experimentation platforms compute every ratio metric this way by default.
