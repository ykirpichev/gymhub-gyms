# Exact Shapley values

Compute exact Shapley values for `n` features. `v` maps every subset of the features to a value: the key is the sorted
feature indices joined by commas (`""` for the empty set, `"0,2"` for features 0 and 2). Return the list of `n`
Shapley values

`phi_i = Σ over subsets S not containing i of |S|! (n − |S| − 1)! / n! · (v[S ∪ {i}] − v[S])`.
