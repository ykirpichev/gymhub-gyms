#### Approach

One matrix product gives all `B²` scores; the correction is one column-wise subtraction; the label of row `i` is
column `i`. Subtracting the row maximum before `exp` keeps large logits finite (the last test has a logit of 300).

#### Why the correction matters

Without it, an item with `q = 0.9` appears in nearly every batch and is pushed down as a negative for nearly every
user, while a rare item is almost never a negative. The model learns to rank rare items above popular ones for
reasons that have nothing to do with the user. Subtracting `ln q_j` raises the logit of frequently sampled items
exactly enough to make the sampled softmax match the full softmax in expectation.

#### Complexity

`O(B² d)` time and `O(B²)` memory. Batches of 4,096 to 65,536 are common for this reason: more in-batch negatives are
nearly free once the embeddings are computed.
