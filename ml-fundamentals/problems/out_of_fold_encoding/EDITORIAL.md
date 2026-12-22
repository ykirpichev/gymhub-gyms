One pass collects sums per category, per fold and per pair; subtraction gives every "all rows but this fold" statistic. The whole job is `O(n)`.

The prior has to be out of fold as well. Using the overall mean leaks a little of the row's own label, most visibly for rare categories, where the prior is nearly the whole encoding. The third case, with folds of very different size, shows it.

New rows use every training row, so their encodings are slightly less noisy than the training ones. That mismatch is accepted in practice; CatBoost avoids it by processing rows in a random order and using only earlier rows.
