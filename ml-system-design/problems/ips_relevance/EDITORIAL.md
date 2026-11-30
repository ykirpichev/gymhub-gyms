#### Approach

Each click is weighted by how unlikely it was that the user even looked at that slot. Under the examination model
$P(\text{click}) = P(\text{examine} \mid \text{pos}) \cdot P(\text{relevant})$, the expectation of
`clicked / propensity` is exactly the relevance, whatever slots the item was shown in.

#### Bias against variance

A slot with propensity `0.02` turns one click into a weight of 50. Clipping the propensity at `0.05` caps it at 20:
the estimate is now biased downwards for items shown that low, but its variance is far smaller. The same trade-off
appears in off-policy evaluation of any recommender ("self-normalised" and "doubly robust" estimators are the next
steps).

#### Where the propensities come from

A small **randomised** experiment (swap the result in slot 1 with the one in slot `k` for a fraction of traffic) or
an intervention harvested from natural A/B tests. They are then fixed for training; the ranker is trained with the
IPS-weighted loss, or with position as a feature that is set to a constant at serving.
