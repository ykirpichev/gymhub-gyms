# Clip gradients by global norm

A single large update threatens to destabilize training. Shrink the combined update while preserving the relative contribution of every layer.

`grads` is a list of gradient tensors (nested lists of floats, any shapes). Compute the **global** L2 norm over every
element of every tensor. If it is larger than `max_norm`, multiply every tensor by `max_norm / (norm + 1e-6)`;
otherwise leave them unchanged.

Return `[norm, clipped]`: the norm before clipping (a float) and the list of tensors in their original shapes.
