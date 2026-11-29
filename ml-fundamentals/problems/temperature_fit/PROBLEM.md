# Fit a temperature

Fit temperature scaling on a validation set. `logits` is `N × C`, `labels` holds `N` classes, and `temps` lists the
candidate temperatures. For each candidate `T`, compute the mean negative log-likelihood of `softmax(logits / T)`
(stable). Return `[best_T, best_nll]` for the candidate with the lowest NLL (the first one on ties).
