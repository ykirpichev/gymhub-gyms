#### Approach

Elementwise min of the plain and clipped terms, then a mean. The `min` makes the objective **pessimistic**: for a
positive advantage it stops rewarding a ratio above `1 + ε` (no gain from pushing a good token's probability up
further this round), and for a negative advantage it stops rewarding a ratio below `1 − ε`. But when a step has made
things worse (ratio 1.5 on a token with negative advantage), the unclipped value is kept, so the gradient pulls back.

#### In a real implementation

Losses are computed on log-probabilities (`ratio = exp(logp_new − logp_old)`), averaged over response tokens only, and
combined with a value loss and a KL term (as a penalty in the reward, or as a separate loss term as in GRPO). How the
mean is taken (per sequence then over the batch, or over all tokens) changes the weight of long responses, which DAPO
and Dr. GRPO showed matters.

**Interview focus:** what the min and the clip do in each sign of the advantage.
