Two details cause most mismatches with PyTorch: the normalization uses the biased variance while the running estimate uses the unbiased one, and `momentum` is the weight of the *new* value, the opposite of the usual convention for optimizers.

With a momentum of 0.1 the running statistics lag by about ten batches. Evaluating right after a sudden change, such as a new learning rate or new data, uses stale numbers. With one or two images per GPU the batch statistics are too noisy to train with; use GroupNorm there.
