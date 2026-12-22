One sort and one sweep per feature, `O(d · n log n)`. The missing rows never enter the sweep; their two sums are added to one side or the other. The cost of learning the default direction is one extra evaluation per boundary.

XGBoost's paper calls this the sparsity-aware split. It speeds up one-hot tables too: zeros are treated as missing, so the sweep visits only the entries that are present.

Common bugs: computing `G` and `H` from the present rows only (the parent score changes from feature to feature), and checking `min_child` before adding the missing rows.
