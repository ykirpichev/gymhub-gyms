# Fit a Gaussian mixture

Implement EM for a mixture of `K` Gaussians with diagonal covariances.

`X` is `n × d`. Start from the given `weights` (K), `means` (K × d) and `variances` (K × d). Run exactly `steps` iterations. Each one:

1. computes the average log-likelihood per point and the responsibilities with the **current** parameters;
2. sets, with `N_k` the total responsibility of component `k`: `weight = N_k / n`, `mean = Σ r·x / N_k` and `variance = Σ r·(x − new mean)² / N_k + floor`.

Return `[weights, means, variances, history]`, with `history` the average log-likelihood from step 1 of each iteration. Points can lie hundreds of standard deviations from every component. `N_k` is never 0.
