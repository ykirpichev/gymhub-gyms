# Why scale the attention scores

Consider dot-product attention without the `sqrt(d_k)` divisor. Query and key entries have approximately zero mean and unit variance, and `d_k` is 128. The attention weights become nearly one-hot and the gradient through softmax approaches zero.

Why does dividing by `sqrt(d_k)` prevent that?
