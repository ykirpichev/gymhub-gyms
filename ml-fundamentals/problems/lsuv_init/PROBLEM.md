# Initialize from data

Rescale the weights of a network, layer by layer, so that one batch of real data keeps its scale (the idea behind LSUV initialization).

The network maps `x` through `L` layers. Layer `l` computes `z = x @ weights[l]`. If `z` has the same width as `x`, the next input is `x + relu(z)` (a residual connection), otherwise `relu(z)`.

Go through the layers in order. Divide `weights[l]` by the standard deviation of `z` over all rows and units (`ddof=0`), so that the rescaled `z` has standard deviation 1. If the standard deviation is below `1e-8`, leave the weights alone. Then compute the next input **with the rescaled weights**.

Return `[factors, sizes]`: the number each layer's weights were multiplied by, and the root mean square of each layer's output (the next input).
