# The training step, in order

Rebuild one SGD update with gradient clipping and a **per-update** learning-rate scheduler. This loop clears old gradients **before the forward pass** and advances the schedule immediately after the weight update. Put the lines in execution order.
