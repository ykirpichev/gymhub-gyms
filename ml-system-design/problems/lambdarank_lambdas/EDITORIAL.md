#### Approach

Three steps: ranks from the current scores, IDCG from the sorted labels, then a double loop over pairs whose labels
differ. Each pair contributes equal and opposite amounts, so the lambdas of one query always sum to zero.

#### Why it works

RankNet's pairwise gradient treats a mistake between ranks 40 and 41 like one between ranks 1 and 2. Multiplying by
`|ΔNDCG|` focuses the model on the top of the list, where users look. Burges et al. showed empirically that following
these gradients improves NDCG directly, even though no loss function was written down first (one was found later).
When the order is already right, `rho` is small because `s_i − s_j` is large and positive: the pair stops pushing.

#### Complexity and practice

`O(n²)` per query, fine for the 100 to 1,000 documents a ranker sees. Production code restricts pairs to those
touching the top `k` (for NDCG@k, a swap of two documents both below `k` has `delta = 0`) and uses vectorised pair
matrices.
