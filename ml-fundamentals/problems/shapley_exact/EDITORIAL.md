#### Approach

Enumerate, for each feature, every subset of the others, and weight its marginal contribution by
`|S|! (n − |S| − 1)! / n!`: the fraction of feature orderings in which exactly the features of `S` come before `i`.
That is the "average over all orders of arrival" definition of the Shapley value. The cost is `O(n · 2ⁿ)` evaluations
of `v`, fine for a handful of features and hopeless for a hundred.

#### In practice

The hard part is `v`. "The model's output when only the features in `S` are known" must be estimated by averaging over
a background dataset for the missing features. KernelSHAP samples coalitions and fits a weighted linear model;
TreeSHAP exploits the tree structure to compute exact values in polynomial time. The tests check the axioms:
efficiency (values sum to `v(N) − v(∅)`), symmetry (the interaction is split evenly) and the dummy property (a feature
that never changes `v` gets 0).

**Interview focus:** the definition as an average over orderings, its cost, and what the axioms buy.
