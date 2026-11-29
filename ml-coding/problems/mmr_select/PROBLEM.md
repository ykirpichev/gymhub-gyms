# Diversify with MMR

Select `k` items with maximal marginal relevance. `rel` holds a relevance score per item and `sim` an item-to-item
similarity matrix. Start with an empty selection; repeatedly add the unselected item maximizing

`lam * rel[i] - (1 - lam) * max(sim[i][j] for j in selected)`

(the max is 0 when nothing is selected yet). Break ties by the lower index. Return the selected indices in the order
they were picked. `k` is at most the number of items.
